"""统一分发一次性的权重 QDQ，管理动态激活量化的生效范围。"""
from contextlib import ExitStack, contextmanager

from src.inference.quant_conv2d import apply_conv2d_weight_qdq, register_conv2d_forward
from src.inference.quant_linear import apply_linear_weight_qdq, register_linear_hooks


def apply_weight_qdq(pipe, weights):
    """只按算子类型分发，返回实际写回的权重名。"""
    keys = {}
    for component, config in weights.items():
        model = getattr(pipe, component)
        kind = config["module_type"]
        if kind == "Linear":
            keys[component] = apply_linear_weight_qdq(model, config)
            detail = f"{config['format']} 分块 {config['block_shape']}"
        elif kind == "Conv2d":
            keys[component] = apply_conv2d_weight_qdq(model, config)
            detail = "按层分组"
        else:
            raise ValueError(f"不支持 {kind} 权重 QDQ")
        print(f"{component} 权重 QDQ {detail}，共 {len(keys[component])} 个 {kind}", flush=True)
    return keys


@contextmanager
def use_activation_qdq(pipe, activation):
    """即使注册或推理中途报错，也要恢复模型原有的前向。"""
    calls = {}
    with ExitStack() as hooks:
        for component, config in (activation or {}).items():
            model = getattr(pipe, component)
            if config["module_type"] == "Linear" and config["format"] == "Q8_0":
                register_linear_hooks(model, component, config, hooks, calls)
            elif config["module_type"] == "Conv2d":
                register_conv2d_forward(model, component, config, hooks, calls)
            else:
                raise ValueError(f"{component} 不支持该激活量化配置")
        yield calls
