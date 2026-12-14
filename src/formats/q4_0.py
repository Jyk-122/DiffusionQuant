"""Q4_0 数值模拟。每个逻辑码占一个 uint8，取值 0 到 15。"""
import torch

from ._blocks import as_blocks, scale_blocks


@torch.no_grad()
def quantize(x: torch.Tensor, block_shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """对 [..., M, K] 的最后两维按 (m, k) 分块，返回同形状的逻辑码和每块一个 FP16 scale。"""
    x = x.float()
    # 绝对值并列时，按块内行优先顺序取首个元素，保留它的符号。
    values = as_blocks(x, block_shape).flatten(-2)
    index = values.abs().argmax(dim=-1, keepdim=True)
    peak = values.gather(-1, index).squeeze(-1)
    peak = torch.where(peak == 0, 0.0, peak)
    scale = peak / -8.0
    inv = torch.where(scale == 0, 0.0, 1.0 / scale)
    codes = torch.trunc(scale_blocks(x, inv, block_shape) + 8.5).clamp(max=15)
    return codes.to(torch.uint8), scale.half()


@torch.no_grad()
def dequantize(codes: torch.Tensor, scales: torch.Tensor, block_shape: tuple[int, int]) -> torch.Tensor:
    """先转 FP32 再减 8，避免 uint8 下溢。用已存的 scale 重建 [..., M, K] 的 FP16 张量。"""
    return scale_blocks(codes.float() - 8.0, scales.float(), block_shape).half()
