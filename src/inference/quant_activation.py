"""在选中 Linear 的前向入口动态模拟 Q8_0 激活。"""
from contextlib import ExitStack, contextmanager
from functools import partial

from src.formats import q8_0
from src.inference.quant_config import matching_linears


def _qdq_input(x, block_shape):
    # Linear 也可以接收单个向量 [K]，此时按 [1, K] 分块。
    values = x.unsqueeze(0) if x.ndim == 1 else x
    codes, scales = q8_0.quantize(values, block_shape)
    return q8_0.dequantize(codes, scales, block_shape).reshape_as(x).to(x.dtype)


def _pre_hook(module, args, kwargs, *, block_shape, calls, name):
    x = args[0] if args else kwargs["input"]
    x_hat = _qdq_input(x, block_shape)
    calls[name] += 1
    if args:
        return (x_hat, *args[1:]), kwargs
    return args, dict(kwargs, input=x_hat)


@contextmanager
def use_activation_qdq(pipe, activation):
    """按组件配置安装输入 hook，返回每层实际调用次数，退出时一并移除。"""
    calls = {}
    with ExitStack() as hooks:
        for component, config in (activation or {}).items():
            if config["module_type"] != "Linear" or config["format"] != "Q8_0":
                raise ValueError("目前仅支持 Linear 输入的 Q8_0 量化")
            layers = matching_linears(getattr(pipe, component), config["module_pattern"], config["block_shape"])
            for path, layer in layers.items():
                name = f"{component}.{path}"
                calls[name] = 0
                hook = partial(_pre_hook, block_shape=config["block_shape"], calls=calls, name=name)
                hooks.enter_context(layer.register_forward_pre_hook(hook, with_kwargs=True))
        yield calls
