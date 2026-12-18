"""按算子类型重建权重、注册动态激活量化。"""
from operator import attrgetter

from src.inference.quant_conv2d import apply_conv2d_weight_qdq, conv2d_activation_forwards
from src.inference.quant_linear import apply_embedding_weight_qdq, apply_linear_weight_qdq, linear_activation_hooks


def apply_weight_qdq(pipe, weights):
    """只按算子类型分发，返回实际写回的权重名。"""
    keys = {}
    for component, config in weights.items():
        model = attrgetter(component)(pipe)
        kind = config["module_type"]
        if kind == "Embedding":
            apply_embedding_weight_qdq(model.weight, config)
            keys[component] = ["weight"]
        elif kind == "Linear":
            keys[component] = apply_linear_weight_qdq(model, config)
        elif kind == "Conv2d":
            keys[component] = apply_conv2d_weight_qdq(model, config)
        else:
            raise ValueError(f"不支持 {kind} 权重 QDQ")
        detail = "按层分组" if kind == "Conv2d" else f"{config['format']} 分块 {config['block_shape']}"
        print(f"{component} 权重 QDQ {detail}，共 {len(keys[component])} 个 {kind}", flush=True)
    return keys


def apply_activation_qdq(pipe, activation):
    """每条管线注册一次，返回的计数字典随每次前向更新。"""
    calls = {}
    linear_hooks = []
    conv_forwards = []
    for component, config in activation.items():
        model = attrgetter(component)(pipe)
        if config["module_type"] == "Linear" and config["format"] == "Q8_0":
            linear_hooks.extend(linear_activation_hooks(model, component, config, calls))
        elif config["module_type"] == "Conv2d":
            conv_forwards.extend(conv2d_activation_forwards(model, component, config, calls))
        else:
            raise ValueError(f"{component} 不支持该激活量化配置")

    # 所有组件的目标层和分块校验通过后，再修改模型。
    for layer, hook in linear_hooks:
        layer.register_forward_pre_hook(hook, with_kwargs=True)
    for layer, forward in conv_forwards:
        layer._conv_forward = forward
    return calls
