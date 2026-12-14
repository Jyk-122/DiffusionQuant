"""打印一次评测的基准分数，也可直接读取已保存的 summary.json。"""
import argparse
import json
from pathlib import Path


def task_complete(task):
    return (
        task["valid"] == task["requested"]
        and task["score"] is not None
        and not (task.get("execution") or {}).get("incomplete")
        and not (task.get("judge_summary") or {}).get("failures")
    )


def task_breakdown(bench, metrics):
    scores = {}
    for metric in metrics:
        # 早期的 summary.json 直接保存了 EvalScope 的 identity 和 categories。
        identity = metric.get("identity", metric)
        dimensions = identity.get("dimensions") or {}
        component = dimensions.get("component")
        if bench == "longtext_bench" and dimensions.get("scope") == "overall":
            for language, subset in metric.get("subsets", {}).items():
                scores[language] = subset["score"]
            for category in metric.get("categories", []):
                for subset in category["subsets"]:
                    if not subset.get("is_aggregate"):
                        scores[subset["name"]] = subset["score"]
        elif bench == "gedit":
            label = {"semantic_consistency": "SC", "perceptual_similarity": "PQ"}.get(identity["name"])
            if label:
                scores[label] = metric["score"]
        elif bench in {"dpg_bench", "qwen_image_bench"} and component:
            scores[component] = metric["score"]

    names = scores.keys()
    if bench == "qwen_image_bench":
        # 只列一级维度，让中英文两行按相同的顺序展示。
        names = ("quality", "aesthetics", "alignment", "real_world_fidelity", "creative_generation")
    return "  ".join(f"{name}={scores[name]:.4f}" for name in names if scores.get(name) is not None)


def print_summary(summary):
    line = "{:<22}  {:<16}  {:>10}  {:>10}  {:>9}"
    print("\n评测汇总")
    print(line.format("Benchmark", "Metric", "Samples", "Score", "vs FP"))
    details = []
    for bench, result in summary["benchmarks"].items():
        for group, task in result.get("tasks", {}).items():
            label = bench if group == bench else f"{bench}/{group}"
            samples = f"{task['valid']}/{task['requested']}"
            score = "N/A" if task["score"] is None else f"{task['score']:.4f}"
            delta = result.get("task_delta", {}).get(group)
            change = "-" if delta is None else f"{delta:+.4f}"
            status = "" if task_complete(task) else "  未完成"
            print(line.format(label, "EvalScope", samples, score, change) + status)
            breakdown = task_breakdown(bench, task.get("metrics", []))
            if breakdown:
                if bench == "gedit":
                    breakdown += f"  Score={score}"
                details.append(f"{label:<22}  {breakdown}")
        if "lpips" in result:
            lpips = result["lpips"]
            print(line.format(bench, f"LPIPS ({lpips['net']})", lpips["pairs"], f"{lpips['mean']:.6f}", "-"))
        if "clip" in result:
            clip = result["clip"]
            print(line.format(bench, "CLIP cosine", clip["images"], f"{clip['mean_cosine']:.6f}", "-"))
    if details:
        print("\n主要分项", *details, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="本次评分目录或其中的 summary.json")
    path = parser.parse_args().path
    if path.is_dir():
        path = path / "summary.json"
    print_summary(json.loads(path.read_text(encoding="utf-8")))
