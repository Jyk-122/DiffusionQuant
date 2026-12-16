"""Linear 权重逐层重建一次，激活在每次前向前动态量化。"""
from fnmatch import fnmatchcase
from functools import partial

import torch

from src.formats import WEIGHT_FORMATS, q8_0


def matching_linears(component, pattern, *block_shapes):
    layers = {name: layer for name, layer in component.named_modules()
              if isinstance(layer, torch.nn.Linear) and fnmatchcase(name, pattern)}
    for name, layer in layers.items():
        for shape in block_shapes:
            if shape and layer.in_features % shape[1]:
                raise ValueError(f"{name} 输入宽度 {layer.in_features} 不能被块宽 {shape[1]} 整除")
    return layers


def qdq_linear_weight(weight, fmt, block_shape):
    codes, scales = fmt.quantize(weight, block_shape)
    return fmt.dequantize(codes, scales, block_shape)


@torch.no_grad()
def apply_linear_weight_qdq(model, config):
    """Linear 按 [Cout, Cin] 分块，直接写回原矩阵。"""
    fmt = WEIGHT_FORMATS[config["format"]]
    shape = config["block_shape"]
    layers = matching_linears(model, config["module_pattern"], shape)
    for layer in layers.values():
        weight = layer.weight
        weight.copy_(qdq_linear_weight(weight, fmt, shape))
    return [f"{name}.weight" for name in layers]


def qdq_linear_activation(x, block_shape):
    # Linear 也可以接收单个向量 [K]，此时按 [1, K] 分块。
    values = x.unsqueeze(0) if x.ndim == 1 else x
    codes, scales = q8_0.quantize(values, block_shape)
    return q8_0.dequantize(codes, scales, block_shape).reshape_as(x).to(x.dtype)


def _linear_pre_hook(module, args, kwargs, *, block_shape, calls, name):
    x = args[0] if args else kwargs["input"]
    x_hat = qdq_linear_activation(x, block_shape)
    calls[name] += 1
    if args:
        return (x_hat, *args[1:]), kwargs
    return args, dict(kwargs, input=x_hat)


def register_linear_hooks(model, component, config, hooks, calls):
    shape = config["block_shape"]
    layers = matching_linears(model, config["module_pattern"], shape)
    for path, layer in layers.items():
        name = f"{component}.{path}"
        calls[name] = 0
        hook = partial(_linear_pre_hook, block_shape=shape, calls=calls, name=name)
        hooks.enter_context(layer.register_forward_pre_hook(hook, with_kwargs=True))
