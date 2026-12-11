"""用本地特征网络和校准权重计算配对 LPIPS。"""
from collections import defaultdict
from statistics import fmean

import lpips
import torch
from evalscope.metrics.vision.metrics import LPIPSScore

from src.artifacts import write_jsonl


class LocalLPIPSScore(LPIPSScore):
    def _init_once(self, net, backbone, calibration, device):
        # 先只创建网络结构，再从指定的两个文件载入权重。
        model = lpips.LPIPS(net=net, pnet_rand=True, pretrained=False, verbose=False)
        features = torch.load(backbone, map_location="cpu", weights_only=True)
        # LPIPS 按段保存特征层，例如 slice1.0.weight 对应 torchvision 的 features.0.weight。
        model.net.load_state_dict({
            name: features["features." + name.split(".", 1)[1]] for name in model.net.state_dict()
        })
        linear = torch.load(calibration, map_location="cpu", weights_only=True)
        # 校准文件中的 lin0、lin1 等对应 model.lins 中相同序号的层。
        model.lins.load_state_dict({name.removeprefix("lin"): value for name, value in linear.items()})
        self.loss_fn = model.eval().to(device)
        self.device = device
        self.resize = False


def score_pairs(pairs, out, net, backbone, calibration, device):
    if backbone is None or calibration is None:
        raise ValueError("LPIPS 需要用 --lpips-backbone 和 --lpips-calibration 指定两个本地权重文件")
    backbone = backbone.expanduser().resolve(strict=True)
    calibration = calibration.expanduser().resolve(strict=True)
    metric = LocalLPIPSScore(net, backbone, calibration, device)

    scores = []
    by_bench = defaultdict(list)
    for row, ref in pairs:
        value = metric.apply([row["image_path"]], [ref["image_path"]])[0]
        scores.append({"id": row["id"], "bench": row["bench"], "subset": row["subset"],
                       "image_path": row["image_path"], "reference_image_path": ref["image_path"], "lpips": value})
        by_bench[row["bench"]].append(value)
    write_jsonl(out / "lpips.jsonl", scores)
    return {bench: {"pairs": len(values), "mean": fmean(values), "net": net,
                    "backbone": str(backbone), "calibration": str(calibration)}
            for bench, values in by_bench.items()}
