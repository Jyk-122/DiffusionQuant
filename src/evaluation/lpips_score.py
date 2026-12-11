"""用 lpips 计算同条件生成图与浮点参考图的感知距离。"""
from collections import defaultdict
from statistics import fmean

import lpips
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from src.artifacts import write_jsonl


def image_tensor(path, device):
    with Image.open(path) as image:
        return to_tensor(image.convert("RGB")).unsqueeze(0).to(device)


@torch.inference_mode()
def score_pairs(pairs, out, net, device):
    metric = lpips.LPIPS(net=net, verbose=False).to(device)
    scores = []
    by_bench = defaultdict(list)
    for row, ref in pairs:
        candidate = image_tensor(row["image_path"], device)
        reference = image_tensor(ref["image_path"], device)
        # to_tensor 输出 [0, 1]，normalize=True 让 lpips 转成所需的 [-1, 1]。
        value = metric(candidate, reference, normalize=True).item()
        scores.append({"id": row["id"], "bench": row["bench"], "subset": row["subset"],
                       "image_path": row["image_path"], "reference_image_path": ref["image_path"], "lpips": value})
        by_bench[row["bench"]].append(value)
    write_jsonl(out / "lpips.jsonl", scores)
    return {
        bench: {"pairs": len(values), "mean": fmean(values), "net": net}
        for bench, values in by_bench.items()
    }
