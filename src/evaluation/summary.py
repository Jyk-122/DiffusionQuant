"""汇总并打印基准分数，也可直接读取已保存的 summary.json。"""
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


def format_score(score):
    return "N/A" if score is None else f"{score:.4f}"


def weighted_mean(values):
    total = count = 0
    for score, valid in values:
        if score is not None:
            total += score * valid
            count += valid
    return total / count if count else None


def gedit_scores(tasks):
    """按各指标的有效样本数合并 GEdit 语言组。"""
    names = {"semantic_consistency": "SC", "perceptual_similarity": "PQ"}
    scores = {"SC": [], "PQ": []}
    for task in tasks:
        for metric in task.get("metrics", []):
            name = metric.get("identity", metric)["name"]
            if name in names:
                valid = metric.get("valid", metric.get("num", task["valid"]))
                scores[names[name]].append((metric["score"], valid))
    return {
        "requested": sum(task["requested"] for task in tasks),
        "valid": sum(task["valid"] for task in tasks),
        # EvalScope 已逐图计算 √(SC × PQ)，直接合并各语言的总分。
        "score": weighted_mean((task["score"], task["valid"]) for task in tasks),
        "SC": weighted_mean(scores["SC"]),
        "PQ": weighted_mean(scores["PQ"]),
    }


def gedit_breakdown(scores):
    return f"SC={format_score(scores['SC'])}  PQ={format_score(scores['PQ'])}"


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

    def print_task(label, task, delta, complete):
        samples = f"{task['valid']}/{task['requested']}"
        score = format_score(task["score"])
        change = "-" if delta is None else f"{delta:+.4f}"
        status = "" if complete else "  未完成"
        row = line.format(label, "EvalScope", samples, score, change)
        if label == "gedit":
            row += f"  {gedit_breakdown(task)}"
        print(row + status)

    for bench, result in summary["benchmarks"].items():
        tasks = result.get("tasks", {})
        deltas = result.get("task_delta", {})
        if bench == "gedit" and tasks:
            # 旧版 summary.json 只保存了各语言的结果。
            overall = result.get("overall") or gedit_scores(tasks.values())
            complete = all(task_complete(task) for task in tasks.values())
            delta = None
            if complete and all(deltas.get(lang) is not None for lang in tasks):
                delta = weighted_mean((deltas[lang], task["valid"]) for lang, task in tasks.items())
            print_task(bench, overall, delta, complete)
            for lang in ("en", "cn"):
                if lang in tasks:
                    label = f"gedit/{lang}"
                    scores = gedit_scores([tasks[lang]])
                    details.append(f"{label:<22}  {gedit_breakdown(scores)}  Score={format_score(scores['score'])}")
        else:
            for group, task in tasks.items():
                label = bench if group == bench else f"{bench}/{group}"
                print_task(label, task, deltas.get(group), task_complete(task))
                breakdown = task_breakdown(bench, task.get("metrics", []))
                if breakdown:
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
