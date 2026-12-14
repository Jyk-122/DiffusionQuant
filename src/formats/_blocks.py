"""Q4_0 和 Q8_0 在 [..., M, K] 的最后两维独立分块与缩放。"""
import torch.nn.functional as F


def _grid_shape(x, block_shape):
    *batch, rows, cols = x.shape
    m, k = block_shape
    if min(rows, cols, m, k) <= 0:
        raise ValueError("矩阵和分块的各维度必须为正")
    if cols % k:
        raise ValueError(f"K={cols} 不能被 k={k} 整除，暂不支持 K 方向尾块")
    return (*batch, (rows + m - 1) // m, cols // k)


def as_blocks(x, block_shape):
    """按 [..., 行块数, 列块数, m, k] 排列，供两种格式计算块内峰值。"""
    *batch, row_blocks, col_blocks = _grid_shape(x, block_shape)
    m, k = block_shape
    pad_rows = row_blocks * m - x.shape[-2]
    if pad_rows:
        # 每个矩阵单独补齐尾行，保留首个绝对值最大元素的位置。
        x = F.pad(x, (0, 0, 0, pad_rows))
    return x.reshape(*batch, row_blocks, m, col_blocks, k).transpose(-3, -2)


def scale_blocks(x, scales, block_shape):
    """使 x[..., i, j] 乘以 scales[..., i // m, j // k]，块内的 k 列通过广播共享。"""
    if scales.shape != _grid_shape(x, block_shape):
        raise ValueError("scale 形状与矩阵分块不匹配")
    m, k = block_shape
    *batch, rows, cols = x.shape
    scales = scales.repeat_interleave(m, dim=-2)[..., :rows, :]
    return (x.reshape(*batch, rows, cols // k, k) * scales.unsqueeze(-1)).reshape_as(x)
