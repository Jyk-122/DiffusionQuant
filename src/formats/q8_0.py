"""Q8_0 数值模拟。每个逻辑码占一个 int8，取值 -127 到 127。"""
import torch

from ._blocks import as_blocks, scale_blocks


@torch.no_grad()
def quantize(x: torch.Tensor, block_shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """对 [..., M, K] 的最后两维按 (m, k) 分块，返回同形状的逻辑码和每块一个 FP16 scale。"""
    x = x.float()
    blocks = as_blocks(x, block_shape)
    scale = blocks.abs().amax(dim=(-2, -1)) / 127.0
    inv = torch.where(scale == 0, 0.0, 1.0 / scale)
    normalized = scale_blocks(x, inv, block_shape)

    # 模拟 roundf 的中点远离零，避免加 0.5 时把略小于半整数的 FP32 值也进位。
    magnitude = normalized.abs()
    lower = magnitude.floor()
    rounded = lower + (magnitude - lower >= 0.5).float()
    codes = torch.copysign(rounded, normalized).to(torch.int8)
    return codes, scale.half()


@torch.no_grad()
def dequantize(codes: torch.Tensor, scales: torch.Tensor, block_shape: tuple[int, int]) -> torch.Tensor:
    """用已存的 scale 在 FP32 中重建 [..., M, K] 张量，最后转为 FP16。"""
    return scale_blocks(codes.float(), scales.float(), block_shape).half()
