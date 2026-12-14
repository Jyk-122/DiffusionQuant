"""Linear 权重在推理前重建一次，后续样本和去噪步复用同一份浮点参数。"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from src.formats import q4_0, q8_0
from src.inference.quant_config import COMPONENTS, matching_linears
from src.utils import file_digest


WEIGHT_FORMATS = {"Q4_0": q4_0, "Q8_0": q8_0}


def qdq_chunks(src, fmt, block_shape):
    """限制临时 FP32 张量大小，分批时不切断行块。Mac 也用它逐批写入临时文件。"""
    m, _ = block_shape
    batch_rows = max(1, 256 // m) * m
    for chunk in src.split(batch_rows):
        codes, scales = fmt.quantize(chunk, block_shape)
        yield chunk, fmt.dequantize(codes, scales, block_shape)


@torch.no_grad()
def apply_weight_qdq(pipe, weights):
    """从已加载的浮点权重进行 QDQ，原位写回，保留参数对象、设备和运行精度。"""
    keys = {}
    for component, config in weights.items():
        if config["module_type"] != "Linear":
            raise ValueError("目前仅支持 Linear 权重")
        fmt = WEIGHT_FORMATS[config["format"]]
        shape = config["block_shape"]
        layers = matching_linears(getattr(pipe, component), config["module_pattern"], shape)
        for layer in layers.values():
            for chunk, restored in qdq_chunks(layer.weight, fmt, shape):
                chunk.copy_(restored)
        keys[component] = [f"{name}.weight" for name in layers]
        print(f"{component} 权重 QDQ {config['format']} 分块 {shape}，共 {len(layers)} 个 Linear", flush=True)
    return keys


def _restore_weight(record, codes, scales, target):
    name, fmt = record["tensor"], record["format"]
    if record.get("packing") not in (None, "none"):
        raise NotImplementedError(f"{name} 暂不支持打包权重，请提供未打包的逻辑码")
    if fmt not in WEIGHT_FORMATS:
        raise ValueError(f"{name} 不支持格式 {fmt}")
    shape = record["block_shape"]
    if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError(f"{name} 分块必须是两个正整数")
    if (codes.shape != target.shape or record.get("original_shape", list(target.shape)) != list(target.shape)
            or record.get("axes", ["out_features", "in_features"]) != ["out_features", "in_features"]):
        raise ValueError(f"{name} 需要与 Linear 权重同形状的逻辑码，预期 {tuple(target.shape)}")
    if fmt == "Q4_0":
        valid = codes.dtype == torch.uint8 and codes.max() <= 15
    else:
        valid = codes.dtype == torch.int8 and codes.min() >= -127
    if not valid or scales.dtype != torch.float16 or not torch.isfinite(scales).all():
        raise ValueError(f"{name} 的 {fmt} 整数码或 FP16 scale 不合法")
    # 导出算法可能优化过整数码，读取时只反量化，不能再次调用 quantize。
    return WEIGHT_FORMATS[fmt].dequantize(codes, scales, tuple(shape))


@torch.no_grad()
def load_quantized_weights(pipe, weight_paths):
    """按组件读取 safetensors 和同目录清单。只含量化项时，其余参数沿用基础模型。"""
    loaded = {}
    patterns = dict(COMPONENTS.values())
    for component, filename in weight_paths.items():
        path = Path(filename)
        manifest_path = path.with_name("quantization_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["component"] != component or not manifest["tensors"]:
            raise ValueError(f"{manifest_path} 需要包含 {component} 的量化张量")
        model = getattr(pipe, component)
        layers = matching_linears(model, patterns[component])
        targets = {f"{name}.weight": layer.weight for name, layer in layers.items()}
        tensors = load_file(str(path), device="cpu")
        keys = []
        for record in manifest["tensors"]:
            name = record["tensor"]
            if name not in targets or name in keys or record.get("file", path.name) != path.name:
                raise ValueError(f"{component} 量化目标或文件不匹配，或记录重复: {name}")
            codes = tensors.pop(record["weight_key"])
            scales = tensors.pop(record["scale_key"])
            targets[name].copy_(_restore_weight(record, codes, scales, targets[name]))
            keys.append(name)

        # 组件包也可附带完整的浮点保留项，禁止静默加载残缺或多余的参数。
        if tensors:
            state = model.state_dict()
            if tensors.keys() != state.keys() - set(keys):
                raise ValueError(f"{path} 的浮点保留项与组件参数不匹配")
            for name, tensor in tensors.items():
                if not tensor.is_floating_point() or tensor.shape != state[name].shape:
                    raise ValueError(f"{name} 需要形状匹配的浮点参数")
                state[name].copy_(tensor)
        loaded[component] = {"sha256": file_digest(path), "manifest_sha256": file_digest(manifest_path),
                             "tensors": manifest["tensors"]}
        print(f"{component} 从 {path} 重建 {len(keys)} 个 Linear", flush=True)
    return loaded
