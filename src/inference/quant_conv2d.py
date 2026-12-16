"""按输出通道重建 Conv2d 权重，在 im2col 展开后的局部窗口上模拟激活量化。"""
from functools import partial

import torch
import torch.nn.functional as F

from src.formats import WEIGHT_FORMATS, q8_0


CHANNEL_LAYOUT = ("kh", "kw", "ic")
KERNEL_LAYOUT = ("ic", "kh", "kw")
STRATEGY_LAYOUT = {
    "per_channel": CHANNEL_LAYOUT,
    "per_group_channel": CHANNEL_LAYOUT,
    "per_group_flatten_channel": CHANNEL_LAYOUT,
    "per_group_flatten_kernel": KERNEL_LAYOUT,
}


def conv2d_group_size(name, weight):
    """检查不依赖卷积形状的分组约束。per_channel 不需要 G。"""
    strategy = weight.get("strategy")
    g = weight.get("group_size")
    if strategy == "per_channel":
        if g is not None:
            raise ValueError(f"{name} 的 per_channel 应省略 group_size")
        return None
    if strategy not in STRATEGY_LAYOUT:
        raise ValueError(f"{name} 未知卷积分组策略 {strategy}")
    if type(g) is not int or g <= 0:
        raise ValueError(f"{name} 需要正整数 group_size")
    if strategy.startswith("per_group_flatten_") and g % 16:
        raise ValueError(f"{name} 的 {strategy} 需要 group_size 是 16 的倍数")
    return g


def resolve_conv2d_layout(name, strategy, layout=None):
    """只开启激活时也可指定 K 顺序。保留原 strategy 切换位宽时，排列保持一致。"""
    if strategy is not None and (not isinstance(strategy, str) or strategy not in STRATEGY_LAYOUT):
        raise ValueError(f"{name} 未知卷积分组策略 {strategy}")
    expected = STRATEGY_LAYOUT.get(strategy, CHANNEL_LAYOUT)
    if layout is None:
        return expected
    if not isinstance(layout, (list, tuple)) or tuple(layout) not in (CHANNEL_LAYOUT, KERNEL_LAYOUT):
        raise ValueError(f"{name}.layout 需要 [kh, kw, ic] 或 [ic, kh, kw]")
    if strategy and tuple(layout) != expected:
        raise ValueError(f"{name} 的 {strategy} 需要 layout={expected}")
    return tuple(layout)


def _conv2d_block_shape(name, layer, spec):
    """除 kernel 展平外，每个输出通道都看成 [Kh × Kw, Cin] 矩阵。"""
    _, cin, kh, kw = layer.weight.shape
    taps = kh * kw
    g = conv2d_group_size(name, spec)
    strategy = spec["strategy"]
    if strategy == "per_channel":
        return taps, cin
    if strategy == "per_group_channel":
        if cin % g:
            raise ValueError(f"{name} 的 {strategy} 需要 G={g} 整除 Cin={cin}")
        return taps, g
    if strategy == "per_group_flatten_kernel":
        if g % taps or cin * taps % g:
            raise ValueError(f"{name} 的 G={g} 必须是 Kh×Kw={taps} 的倍数且整除 K={cin * taps}")
        return 1, g
    if strategy == "per_group_flatten_channel":
        if cin % g:
            raise ValueError(f"{name} 的 {strategy} 需要 G={g} 整除 Cin={cin}")
        return 1, g
    raise ValueError(f"{name} 未知卷积分组策略 {strategy}")


@torch.no_grad()
def apply_conv2d_weight_qdq(model, config):
    """先核对所有层的分组，再逐层重建完整权重。输入、bias 和 forward 保持不变。"""
    modules = dict(model.named_modules())
    targets = {}
    for name, spec in config["layers"].items():
        layer = modules.get(name)
        if not isinstance(layer, torch.nn.Conv2d):
            raise ValueError(f"{name} 不存在或不是 Conv2d")
        if spec["format"] == "FP16":
            continue
        shape = _conv2d_block_shape(name, layer, spec)
        layout = resolve_conv2d_layout(name, spec["strategy"])
        targets[name] = (layer.weight, WEIGHT_FORMATS[spec["format"]], shape, layout)

    for weight, fmt, shape, layout in targets.values():
        # kernel 的 K 顺序为 (ic, kh, kw)。其余策略在 (kh, kw, ic) 顺序上统计峰值。
        if layout == KERNEL_LAYOUT:
            values = weight.flatten(1)
            codes, scales = fmt.quantize(values, shape)
            restored = fmt.dequantize(codes, scales, shape)
        else:
            values = weight.flatten(2).transpose(1, 2)
            codes, scales = fmt.quantize(values, shape)
            restored = fmt.dequantize(codes, scales, shape)
            restored = restored.transpose(1, 2)
        weight.copy_(restored.reshape_as(weight))
    return [f"{name}.weight" for name in targets]


def _check_activation(name, layer, spec):
    """形状按每个卷积组独立计算。M 允许尾块，K 只接受完整分组。"""
    if spec["format"] != "Q8_0":
        raise ValueError(f"{name} 不支持激活量化格式 {spec['format']}")
    _, cin, kh, kw = layer.weight.shape
    _, k = spec["block_shape"]
    if cin * kh * kw % k:
        raise ValueError(f"{name} 的激活 k={k} 必须整除 K={cin * kh * kw}")
    if spec["strategy"] in ("per_group_channel", "per_group_flatten_channel") and cin % k:
        raise ValueError(f"{name} 的激活 k={k} 必须整除 Cin={cin}")
    if spec["strategy"] == "per_group_flatten_kernel" and k % (kh * kw):
        raise ValueError(f"{name} 的激活 k={k} 必须包含完整的 Kh×Kw={kh * kw} 空间核")


def qdq_conv2d_activation(activations, block_shape):
    """每张图的每个卷积组独立对 [Hout × Wout, K] 的连续行块做 Q8_0。"""
    codes, scales = q8_0.quantize(activations, block_shape)
    return q8_0.dequantize(codes, scales, block_shape).to(activations.dtype)


def _conv2d_windows(layer, x):
    """得到 [batch, groups, oh, ow, ic, kh, kw] 视图，ic 是组内通道。"""
    if isinstance(layer.padding, str):
        pad = layer._reversed_padding_repeated_twice
    else:
        # Qwen 的子类会在构造后把 padding 设为 0，须读取当前值。
        ph, pw = layer.padding
        pad = (pw, pw, ph, ph)
    if any(pad):
        mode = "constant" if layer.padding_mode == "zeros" else layer.padding_mode
        x = F.pad(x, pad, mode=mode)

    kh, kw = layer.kernel_size
    sh, sw = layer.stride
    dh, dw = layer.dilation
    # unfold 仅建立窗口视图。每行按 ow 递增，重叠窗口里的同一像素可得到不同重建值。
    windows = x.unfold(2, (kh - 1) * dh + 1, sh).unfold(3, (kw - 1) * dw + 1, sw)
    windows = windows[..., ::dh, ::dw]
    return windows.unflatten(1, (layer.groups, -1)).permute(0, 1, 3, 4, 2, 5, 6)


# 单批 QDQ 的元素预算，完整 im2col 矩阵另占内存。
_MAX_PATCH_ELEMENTS = 8 * 1024 * 1024


@torch.no_grad()
def quantized_conv2d_forward(layer, x, weight, bias, *, layout, block_shape):
    """仅替换 Conv2d 内部的二维计算，保留外层的单帧维度处理和显式 padding。"""
    unbatched = x.ndim == 3
    if unbatched:
        x = x.unsqueeze(0)
    windows = _conv2d_windows(layer, x)
    batch, groups, oh, ow = windows.shape[:4]
    cout, cin, kh, kw = weight.shape
    if layout == CHANNEL_LAYOUT:
        # 对窗口和权重同步应用 (ic, kh, kw) -> (kh, kw, ic)。
        windows = windows.movedim(-3, -1)
        weight = weight.movedim(-3, -1)
    # 完整展开 im2col，每个输出位置对应 M 维的一行。
    m_total = oh * ow
    k_total = cin * kh * kw
    activations = windows.reshape(batch, groups, m_total, k_total)
    matrix = weight.reshape(groups, cout // groups, k_total)

    # 沿 M 分批，非末批的行数对齐到 m 的整数倍。
    m, _ = block_shape
    batch_m = _MAX_PATCH_ELEMENTS // (batch * groups * k_total)
    batch_m = max(m, batch_m // m * m)
    result = x.new_empty((batch, groups, cout // groups, m_total))
    for start in range(0, m_total, batch_m):
        end = min(start + batch_m, m_total)
        restored = qdq_conv2d_activation(activations[:, :, start:end, :], block_shape)
        if groups == 1:
            y = F.linear(restored, matrix[0], bias)
        else:
            y = restored @ matrix.transpose(1, 2)
            if bias is not None:
                y = y + bias.reshape(groups, 1, -1)
        result[..., start:end] = y.transpose(-2, -1)
    result = result.reshape(batch, cout, oh, ow)
    return result.squeeze(0) if unbatched else result


def _conv_forward(layer, input, weight, bias, *, spec, calls, name):
    result = quantized_conv2d_forward(layer, input, weight, bias, layout=spec["layout"],
                                      block_shape=spec["block_shape"])
    calls[name] += 1
    return result


def register_conv2d_forward(model, component, config, hooks, calls):
    """只在当前实例接管 _conv_forward，退出时恢复原实例属性或类方法。"""
    modules = dict(model.named_modules())
    for path, spec in config["layers"].items():
        layer = modules.get(path)
        name = f"{component}.{path}"
        if not isinstance(layer, torch.nn.Conv2d):
            raise ValueError(f"{name} 不存在或不是 Conv2d")
        _check_activation(name, layer, spec)
        calls[name] = 0
        if "_conv_forward" in vars(layer):
            hooks.callback(setattr, layer, "_conv_forward", layer._conv_forward)
        else:
            hooks.callback(delattr, layer, "_conv_forward")
        layer._conv_forward = partial(_conv_forward, layer, spec=spec, calls=calls, name=name)
