"""离线评分：读取现成图片，本地视觉裁判负责专项评测，浮点输出用于配对 LPIPS。"""
import argparse
import json
import os
import tempfile
from collections import defaultdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

from src.artifacts import file_digest, fingerprint, read_jsonl, write_json, write_jsonl
from src.benchmarks import SUBSETS


def load_run(folder, benches, ids=None):
    from PIL import Image

    rows = {}
    for row in read_jsonl(folder / "samples.jsonl"):
        if (benches and row["bench"] not in benches) or (ids is not None and row["id"] not in ids):
            continue
        if row["id"] in rows:
            raise ValueError(f"{folder}: 重复的样本 ID {row['id']}")
        for key in ("image_path", "source_image_path"):
            if key in row:
                path = (folder / row[key]).resolve(strict=True)
                row[key] = str(path)
        with Image.open(row["image_path"]) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError(f"{row['id']}: 输出图片尺寸与清单不一致")
        if row["bench"] == "gedit" and file_digest(row["source_image_path"]) != row["source_sha256"]:
            raise ValueError(f"{row['id']}: 编辑原图已改变")
        rows[row["id"]] = row
    if not rows:
        raise ValueError(f"{folder}: 所选基准没有样本")
    missing = set(benches or []) - {r["bench"] for r in rows.values()}
    if missing:
        raise ValueError(f"{folder}: 缺少基准 {', '.join(sorted(missing))}")
    return rows


def paired_rows(candidate, reference):
    fields = ("bench", "subset", "source_id", "seed", "prompt", "width", "height",
              "sampling_id", "noise_sha256")
    pairs = []
    for key, row in candidate.items():
        if key not in reference:
            raise ValueError(f"浮点清单缺少 {key} ({row['bench']}/{row['source_id']})")
        ref = reference[key]
        required = (*fields, "source_sha256") if row["bench"] == "gedit" else fields
        changed = [f for f in required if row.get(f) is None or row[f] != ref.get(f)]
        if changed:
            raise ValueError(f"{key} 的配对条件不同: {', '.join(changed)}")
        pairs.append((row, ref))
    return pairs


def score_pairs(pairs, out, net, device):
    import torch
    from torchvision.models import AlexNet_Weights, SqueezeNet1_1_Weights
    from evalscope.metrics.vision.metrics import LPIPSScore

    weights = {"alex": AlexNet_Weights.IMAGENET1K_V1, "squeeze": SqueezeNet1_1_Weights.IMAGENET1K_V1}[net]
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[1]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"离线 LPIPS 缺少权重 {checkpoint}。请预先缓存 {weights.url}")
    metric = LPIPSScore(net=net, device=device, resize=False)
    scores = []
    by_bench = defaultdict(list)
    for row, ref in pairs:
        value = float(metric.apply([row["image_path"]], [ref["image_path"]])[0])
        scores.append({"id": row["id"], "bench": row["bench"], "subset": row["subset"],
                       "image_path": row["image_path"], "reference_image_path": ref["image_path"], "lpips": value})
        by_bench[row["bench"]].append(value)
    write_jsonl(out / "lpips.jsonl", scores)
    return {bench: {"pairs": len(values), "mean": fmean(values), "net": net} for bench, values in by_bench.items()}


def judge_settings(bench, args):
    if bench == "qwen_image_bench":
        return {"model_id": args.qwen_judge_model, "api_url": args.qwen_judge_url, "revision": args.qwen_judge_revision,
                "generation_config": {"seed": 42, "temperature": 0, "top_p": 1.0, "top_k": 1,
                                      "repetition_penalty": 1.05, "max_tokens": 4096,
                                      "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}}
    return {"model_id": args.judge_model, "api_url": args.judge_url, "revision": args.judge_revision,
            "generation_config": {"temperature": 0, "max_tokens": 1024}}


def evaluate(args):
    run = args.run_dir.resolve()
    records = load_run(run, args.bench)
    modes = args.metrics or (["tasks", "lpips"] if args.reference_dir else ["tasks"])
    pairs = []
    if args.reference_dir:
        if args.reference_dir.resolve() == run:
            raise ValueError("请分别指定候选运行和浮点参考运行")
        reference = load_run(args.reference_dir, {r["bench"] for r in records.values()}, records.keys())
        pairs = paired_rows(records, reference)
    if "lpips" in modes and not pairs:
        raise ValueError("lpips 需要 --reference-dir 指向浮点运行")
    if "clip" in modes and not any(r["bench"] == "dpg_bench" for r in records.values()):
        raise ValueError("CLIPScore 使用 DPG 英文提示词，所选基准需包含 dpg_bench")
    folder = run / "metrics"
    folder.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=folder))
    summary = {"evalscope": version("evalscope"), "benchmarks": {}, "output": str(out)}
    for row in records.values():
        summary["benchmarks"].setdefault(row["bench"], {})
    if pairs and "lpips" in modes:
        for bench, result in score_pairs(pairs, out, args.lpips_net, args.device).items():
            summary["benchmarks"][bench]["lpips"] = result
        write_json(out / "summary.json", summary)
    if "clip" in modes:
        from src.evaluation.clip_score import score_prompts
        dpg = [r for r in records.values() if r["bench"] == "dpg_bench"]
        summary["benchmarks"]["dpg_bench"]["clip"] = score_prompts(dpg, args.clip_model, args.device, out)
        write_json(out / "summary.json", summary)
    incomplete = []
    if "tasks" in modes:
        from src.evaluation.evalscope_runner import task_scores

        os.environ.setdefault("EVALSCOPE_API_KEY", "EMPTY")
        for bench, result in summary["benchmarks"].items():
            rows = [r for r in records.values() if r["bench"] == bench]
            settings = judge_settings(bench, args)
            result["judge"] = settings
            scorer = {k: v for k, v in settings.items() if k != "revision"}
            key = os.environ["EVALSCOPE_API_KEY"]
            scorer["api_key"] = os.getenv("QWEN_JUDGE_API_KEY", key) if bench == "qwen_image_bench" else key
            scores = task_scores(bench, rows, out, scorer, args.workers)
            cohort = sorted((r["id"], r["sampling_id"], r["noise_sha256"], r["prompt"], r.get("source_sha256"),
                             fingerprint([r.get("questions"), r.get("text"), r.get("dims_en"), r.get("category")]))
                            for r in rows)
            signature = fingerprint([cohort, settings, summary["evalscope"]])
            result.update(tasks=scores, cohort=signature)
            valid = all(g["valid"] == g["requested"] and g["score"] is not None
                        and not (g["execution"] or {}).get("incomplete")
                        and not (g["judge_summary"] or {}).get("failures") for g in scores.values())
            if not valid:
                incomplete.append(bench)
            elif args.reference_dir:
                cache = args.reference_dir / "metrics" / f"{bench}-tasks.json"
                if cache.exists():
                    baseline = json.loads(cache.read_text())
                    if baseline["cohort"] == signature:
                        result["task_delta"] = {g: s["score"] - baseline["tasks"][g]["score"] for g, s in scores.items()}
            if valid:
                write_json(folder / f"{bench}-tasks.json", {"tasks": scores, "cohort": signature})
            write_json(out / "summary.json", summary)
    print(f"评分结果: {out / 'summary.json'}")
    if incomplete:
        raise RuntimeError(f"以下基准有未评分样本，详见有效数和 reviews: {', '.join(incomplete)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="推理脚本打印的本次运行目录")
    parser.add_argument("--reference-dir", type=Path, help="浮点运行目录，用于配对和分数变化")
    parser.add_argument("--bench", nargs="+", choices=list(SUBSETS))
    parser.add_argument("--metrics", nargs="+", choices=["tasks", "lpips", "clip"],
                        help="默认算专项分，有参考运行时也算 LPIPS。clip 可选，用于 DPG 英文提示词")
    parser.add_argument("--clip-model", type=Path, help="可选 CLIPScore 的本地 Hugging Face CLIP 模型目录")
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--judge-revision", default=os.getenv("JUDGE_REVISION"), help="实际部署的本地裁判权重版本，写入报告")
    parser.add_argument("--judge-url", default=os.getenv("JUDGE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--qwen-judge-model", default=os.getenv("QWEN_JUDGE_MODEL", "Qwen/Qwen-Image-Bench"))
    parser.add_argument("--qwen-judge-url", default=os.getenv("QWEN_JUDGE_URL", "http://127.0.0.1:8001/v1"),
                        help="Qwen-Image-Bench 专用 Q-Judger 服务")
    parser.add_argument("--qwen-judge-revision", default=os.getenv("QWEN_JUDGE_REVISION"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lpips-net", choices=["alex", "squeeze"], default="alex")
    parser.add_argument("--device", default="cpu", help="LPIPS 和 CLIP 的计算设备")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    if args.metrics and "clip" in args.metrics and not (args.clip_model and args.clip_model.is_dir()):
        parser.error("--metrics clip 需要用 --clip-model 指定本地 CLIP 权重目录")
    evaluate(args)


if __name__ == "__main__":
    main()
