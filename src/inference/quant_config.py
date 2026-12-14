"""Mac 单图与服务器推理共用的量化参数。"""
from fnmatch import fnmatchcase
from pathlib import Path


# 命令行使用 dit，Diffusers 管线和组件文件使用 transformer。
COMPONENTS = {
    "text_encoder": ("text_encoder", "model.language_model.layers.*"),
    "dit": ("transformer", "transformer_blocks.*"),
}


def add_quantization_args(parser, *, weight_files=False):
    parser.add_argument("--components", nargs="+", choices=COMPONENTS,
                        help="只量化选中的组件，省略时按非浮点格式或权重路径自动选择")
    for name in COMPONENTS:
        group = parser.add_argument_group(name)
        prefix = "--" + name.replace("_", "-")
        group.add_argument(f"{prefix}-weight-format", choices=("fp16", "q4_0", "q8_0"), default="fp16",
                           help="fp16 表示关闭权重 QDQ，保留原运行精度")
        group.add_argument(f"{prefix}-group-size", type=int, help="每行相邻多少个权重共享一个 scale")
        if weight_files:
            group.add_argument(f"{prefix}-weight-path", type=Path, help="带同目录清单的组件 safetensors 文件")
        group.add_argument(f"{prefix}-activation-format", choices=("fp16", "q8_0"), default="fp16")
        group.add_argument(f"{prefix}-activation-block-shape", type=int, nargs=2, metavar=("M", "K"))


def quantization_config(args):
    """只保留生效的设置。权重文件与在线权重 QDQ 互斥，激活独立开关。"""
    config = {"weights": {}, "weight_paths": {}, "activation": {}}
    if args.mode == "baseline":
        return config
    for name, (attr, pattern) in COMPONENTS.items():
        if args.components and name not in args.components:
            continue
        prefix = "--" + name.replace("_", "-")
        weight = getattr(args, f"{name}_weight_format")
        path = getattr(args, f"{name}_weight_path", None)
        activation = getattr(args, f"{name}_activation_format")
        if weight == activation == "fp16" and not path:
            if args.components:
                raise ValueError(f"{name} 至少需要开启权重或激活量化")
            continue
        target = {"module_pattern": pattern, "module_type": "Linear"}
        if path:
            if weight != "fp16":
                raise ValueError(f"{prefix}-weight-path 和权重 QDQ 不能同时启用")
            config["weight_paths"][attr] = str(path.expanduser().resolve(strict=True))
        elif weight != "fp16":
            size = getattr(args, f"{name}_group_size")
            if size is None or size <= 0:
                raise ValueError(f"权重量化需要指定正整数 {prefix}-group-size")
            config["weights"][attr] = dict(target, format=weight.upper(), block_shape=(1, size))
        if activation != "fp16":
            block = getattr(args, f"{name}_activation_block_shape")
            if not block or min(block) <= 0:
                raise ValueError(f"激活量化需要指定两个正整数 {prefix}-activation-block-shape M K")
            config["activation"][attr] = dict(target, format=activation.upper(), block_shape=tuple(block))
    if args.mode == "quant" and not any(config.values()):
        raise ValueError("quant 模式至少需要一个量化组件")
    return config


def matching_linears(component, pattern, *block_shapes):
    import torch

    layers = {name: layer for name, layer in component.named_modules()
              if isinstance(layer, torch.nn.Linear) and fnmatchcase(name, pattern)}
    if not layers:
        raise ValueError(f"没有匹配 {pattern} 的 Linear")
    for name, layer in layers.items():
        for shape in block_shapes:
            if shape and layer.in_features % shape[1]:
                raise ValueError(f"{name} 输入宽度 {layer.in_features} 不能被块宽 {shape[1]} 整除")
    return layers
