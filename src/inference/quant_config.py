"""Mac 单图和服务器共用同一份 YAML，按组件读取量化策略。"""
from pathlib import Path

import yaml


EMBED_TOKENS = "text_encoder.model.language_model.embed_tokens"

# 每组从管线中的对应子模块开始匹配，层名相对于该子模块。
LINEAR_COMPONENTS = {
    "language_model": ("text_encoder.model.language_model", "layers.*"),
    "visual": ("text_encoder.model.visual", [
        "blocks.*.attn.*", "blocks.*.mlp.linear_fc1", "merger.*", "deepstack_merger_list.*",
    ]),
    "dit": ("transformer", "transformer_blocks.*"),
}


def add_quantization_args(parser):
    parser.add_argument("--quant-config", type=Path, help="量化 YAML，包含 Embedding、Linear 和 VAE 卷积配置")


def _read_yaml(path):
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"无法读取量化配置 {path}，{error}") from error
    if not isinstance(data, dict) or not data or data.keys() - {"text_encoder", "dit", "vae"}:
        raise ValueError(f"{path} 顶层需要使用 text_encoder、dit 或 vae")
    encoder = data.pop("text_encoder", {})
    if not _enabled("text_encoder", encoder):
        return data
    if encoder.keys() - {"enabled", "embed_tokens", "language_model", "visual"}:
        raise ValueError("请将 text_encoder 的量化参数分别放到 embed_tokens、language_model 和 visual 下")
    encoder.pop("enabled", None)
    return {**encoder, **data}


def _enabled(name, section):
    if not isinstance(section, dict) or not isinstance(section.get("enabled", True), bool):
        raise ValueError(f"{name} 需要参数字典，enabled 需要填写 true 或 false")
    return section.get("enabled", True)


def _block_shape(name, block):
    if not isinstance(block, list) or len(block) != 2 or any(type(x) is not int or x <= 0 for x in block):
        raise ValueError(f"{name} 需要两个正整数 [M, K]")
    return tuple(block)


def _weight_and_activation(name, section):
    """两项可独立省略或设为 fp16。分块只在对应量化开启时生效。"""
    weight = section.get("weight", {})
    activation = section.get("activation", {})
    if not isinstance(weight, dict) or not isinstance(activation, dict):
        raise ValueError(f"{name} 的 weight 和 activation 必须是参数字典")
    if weight.keys() - {"format", "strategy", "group_size"} or activation.keys() - {"format", "block_shape"}:
        raise ValueError(f"{name} 的 weight 或 activation 包含不支持的参数")
    fmt = str(weight.get("format", "fp16")).upper()
    if fmt not in ("FP16", "Q4_0", "Q8_0"):
        raise ValueError(f"{name}.weight.format 需要为 fp16、Q4_0 或 Q8_0")
    act = str(activation.get("format", "fp16")).upper()
    if act == "FP16":
        return fmt, None
    if act != "Q8_0":
        raise ValueError(f"{name}.activation.format 需要为 fp16 或 Q8_0")
    return fmt, _block_shape(f"{name}.activation.block_shape", activation.get("block_shape"))


def _configure_conv2d(config, vae):
    from src.inference.quant_conv2d import conv2d_group_size, resolve_conv2d_layout

    profiles = vae.get("profiles", {})
    if (vae.get("module_type") != "Conv2d" or not isinstance(profiles, dict)
            or not isinstance(vae.get("layers"), dict) or not vae["layers"]):
        raise ValueError("VAE 需要在 YAML 中指定 Conv2d、profiles 和 layers")
    weights, activations = {}, {}
    for name, key in vae["layers"].items():
        profile = profiles.get(key) if isinstance(key, str) else None
        if not isinstance(profile, dict):
            raise ValueError(f"vae.{name} 引用了不存在的配置 {key}")
        label = f"vae.{name} ({key})"
        fmt, block = _weight_and_activation(label, profile)
        weight = profile.get("weight", {})
        strategy = weight.get("strategy")
        layout = resolve_conv2d_layout(label, strategy, profile.get("layout"))
        spec = {"profile": key, "format": fmt}
        g = None
        if fmt != "FP16":
            g = conv2d_group_size(label, weight)
            spec["strategy"] = strategy
            if g is not None:
                spec["group_size"] = g
        weights[name] = spec

        if block is None:
            continue
        m, k = block
        if m % 16 or k % 16:
            raise ValueError(f"{label} 激活的 m 和 k 均须是 16 的倍数")
        if g is not None and strategy.startswith("per_group_flatten_") and k != g:
            raise ValueError(f"{label} 的 {strategy} 需要激活 k={k} 与权重 G={g} 相同")
        if g is not None and strategy == "per_group_channel" and g % k:
            raise ValueError(f"{label} 激活 k={k} 必须整除通道组 G={g}，避免跨越权重 scale")
        activations[name] = dict(profile=key, format="Q8_0", block_shape=block, layout=layout, strategy=strategy)

    if any(spec["format"] != "FP16" for spec in weights.values()):
        config["weights"]["vae"] = {"module_type": "Conv2d", "layers": weights}
    if activations:
        config["activation"]["vae"] = {"module_type": "Conv2d", "layers": activations}


def _configure_matrix(config, name, section):
    if name == "embed_tokens":
        if section.keys() - {"enabled", "weight"}:
            raise ValueError("embed_tokens 只支持 enabled 和 weight，不做激活量化")
        component = EMBED_TOKENS
        target = {"module_type": "Embedding"}
    else:
        component, pattern = LINEAR_COMPONENTS[name]
        if section.get("module_type", "Linear") != "Linear":
            raise ValueError(f"{name} 只支持 Linear")
        target = {"module_type": "Linear", "module_pattern": section.get("module_pattern", pattern)}

    fmt, block = _weight_and_activation(name, section)
    if fmt != "FP16":
        size = section["weight"].get("group_size")
        if type(size) is int:
            size = [1, size]
        shape = _block_shape(f"{name}.weight.group_size", size)
        config["weights"][component] = dict(target, format=fmt, block_shape=shape)
    if block is not None:
        config["activation"][component] = dict(target, format="Q8_0", block_shape=block)


def quantization_config(args):
    """从 YAML 展开各组件实际执行和记录的量化参数。"""
    config = {"weights": {}, "activation": {}}
    if args.mode == "baseline":
        return config
    if not args.quant_config:
        if args.mode == "quant":
            raise ValueError("量化推理需要通过 --quant-config 指定 YAML 文件")
        return config

    for name, section in _read_yaml(args.quant_config.expanduser()).items():
        if not _enabled(name, section):
            continue
        if name == "vae":
            _configure_conv2d(config, section)
        else:
            _configure_matrix(config, name, section)
    if args.mode == "quant" and not any(config.values()):
        raise ValueError("quant 模式需要在 YAML 中至少启用一项量化")
    return config
