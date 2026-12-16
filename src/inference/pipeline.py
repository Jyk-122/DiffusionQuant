"""单图和基准推理共用的 Qwen-Image-2.1-Turbo 管线和采样设置。"""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImage21Pipeline
from diffusers.models.attention_dispatch import attention_backend

from src.inference.quant import apply_activation_qdq, apply_weight_qdq


def inference_sigmas(checkpoint_sigmas, num_steps):
    """沿 checkpoint 的步序做线性插值，最后的 0 由调度器追加。"""
    curve = [*(checkpoint_sigmas or [1.0]), 0.0]
    positions = np.linspace(0, len(curve) - 1, num_steps, endpoint=False)
    return np.interp(positions, range(len(curve)), curve).tolist()


def fp32_norm_forward(forward):
    @wraps(forward)
    def normalize(x, *args, **kwargs):
        return forward(x.float(), *args, **kwargs).to(x.dtype)
    return normalize


def load_pipeline(model, quantization, *, device="cuda", dtype="float16"):
    """加载模型，按 YAML 重建权重并为当前管线注册激活量化。"""
    path = Path(model).expanduser().resolve(strict=True)
    pipe = QwenImage21Pipeline.from_pretrained(path, dtype=getattr(torch, dtype), local_files_only=True)
    pipe.text_encoder.set_attn_implementation("sdpa")
    for component in (pipe.transformer, pipe.text_encoder, pipe.vae):
        component.eval()
        for layer in component.modules():
            # 只处理单输入、返回归一化张量的层，保留 AdaLayerNorm 的调制和线性层。
            if isinstance(layer, (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.RMSNorm)) or type(layer).__name__ in {
                "RMSNorm", "QwenImage21ZeroCenterRMSNorm", "Qwen3VLTextRMSNorm", "QwenImage21RMS_norm",
            }:
                layer.float()
                layer.forward = fp32_norm_forward(layer.forward)
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe.to(device)

    if quantization["weights"]:
        quantization["weight_keys"] = apply_weight_qdq(pipe, quantization["weights"])
    if quantization["activation"]:
        quantization["activation_calls"] = apply_activation_qdq(pipe, quantization["activation"])
    return pipe


@contextmanager
def inference_context():
    """单图和基准生图使用相同的推理模式和注意力后端。"""
    with (
        torch.inference_mode(),
        attention_backend("native"),
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
    ):
        yield
