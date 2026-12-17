"""按运行目录对比已保存的评测结果，直接从 DPG reviews 统计逐题准确率。"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

from src.evaluation.summary import format_score, gedit_scores


def read_reviews(files):
    for path in files:
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)["sample_score"]


def dpg_rows(files, task=None):
    correct = Counter()
    total = Counter()
    image_scores = []
    valid = images = 0
    for sample in read_reviews(files):
        images += 1
        score = sample["score"]
        # 题号只在当前图片内有效。整张图被排除时，已答对的题也不参与统计。
        answers = {}
        if score["status"] in {"success", "degraded", "fallback"} and score["value"]:
            valid += 1
            if "dpg_score" in score["value"]:
                image_scores.append(score["value"]["dpg_score"])
            for attempt in score["metadata"]["judge_attempts"]:
                if attempt["status"] == "success":
                    answers[str(attempt["case_id"])] = attempt["parsed_value"]["answer"]

        # 分类分数用原始 yes/no，依赖修正只用于 EvalScope 已算好的图片总分。
        for question in sample["sample_metadata"]["questions"]:
            answer = answers.get(str(question["proposition_id"]))
            for field in ("category_broad", "category_detailed"):
                category = (question.get(field) or "").strip().lower()
                if category:
                    key = f"{field}/{category}"
                    total[key] += int(answer in ("yes", "no"))
                    correct[key] += int(answer == "yes")

    # 只有 reviews 时，直接平均已保存的逐图总分。
    if task is None:
        task = {
            "valid": valid,
            "requested": images,
            "score": fmean(image_scores) if valid and len(image_scores) == valid else None,
        }
    rows = {
        "Samples": f"{task['valid']}/{task['requested']}",
        "Score": format_score(task["score"]),
    }
    for key, n in total.items():
        yes = correct[key]
        rows[key] = f"{yes / n:.2%} ({yes}/{n})" if n else "N/A (0/0)"
    return rows


def task_rows(bench, result):
    """展开 summary.json 中的语言、场景、编辑任务及各级评分维度。"""
    tasks = result["tasks"]
    rows = {}
    if bench == "gedit":
        overall = result.get("overall") or gedit_scores(tasks.values())
        rows["Samples"] = f"{overall['valid']}/{overall['requested']}"
        rows["Score"] = format_score(overall["score"])
        for name in ("SC", "PQ"):
            rows[name] = format_score(overall[name])

    for group, task in tasks.items():
        prefix = "" if group == bench else f"{group}/"
        rows[prefix + "Samples"] = f"{task['valid']}/{task['requested']}"
        rows[prefix + "Score"] = format_score(task["score"])
        for metric in task.get("metrics", []):
            identity = metric.get("identity", metric)
            dims = identity.get("dimensions") or {}
            name = dims.get("component") or dims.get("category") or "Score"
            if bench == "gedit":
                name = {
                    "semantic_consistency": "SC",
                    "perceptual_similarity": "PQ",
                    "normalized_score": "Score",
                }[identity["name"]]
            if bench == "dpg_bench" and "component" in dims:
                rows["category_broad/" + name] = f"{metric['score']:.2%}" if metric["score"] is not None else "N/A"
                continue
            if name != "Score":
                rows[prefix + name] = format_score(metric["score"])
            subsets = metric.get("subsets", {})
            if "categories" in metric:
                # 早期 summary.json 沿用 EvalScope 的 categories/subsets 结构。
                subsets = {
                    s["name"]: s
                    for category in metric["categories"]
                    for s in category["subsets"]
                    if not s.get("is_aggregate")
                }
            for subset, value in subsets.items():
                if subset != "default":
                    rows[f"{prefix}{subset}/{name}"] = format_score(value["score"])
    return rows


def read_run(run):
    """评分可能分批执行。各基准的专项、LPIPS、CLIP 分别保留最新一份。"""
    if not run.is_dir():
        raise SystemExit(f"运行目录不存在: {run}")
    metrics = run / "metrics"
    folders = sorted(metrics.glob("*/")) if metrics.is_dir() else [run]
    tasks = {}
    rows = {}
    for folder in folders:
        summary = folder / "summary.json"
        results = {}
        if summary.is_file():
            results = json.loads(summary.read_text(encoding="utf-8"))["benchmarks"]
        # 让逐题记录与同一批次的 DPG 总分一起更新，避免混入旧分项。
        reviews = sorted((folder / "dpg_bench/dpg_bench/reviews/saved-images").glob("*.jsonl"))
        if reviews:
            results.setdefault("dpg_bench", {})["reviews"] = reviews
        for bench, result in results.items():
            if result.get("tasks") or result.get("reviews"):
                tasks[bench] = result
            if "lpips" in result:
                lpips = result["lpips"]
                rows[bench, f"LPIPS ({lpips['net']})"] = f"{lpips['mean']:.6f}"
            if "clip" in result:
                rows[bench, "CLIP cosine"] = f"{result['clip']['mean_cosine']:.6f}"

    for bench, result in tasks.items():
        if bench == "dpg_bench" and result.get("reviews"):
            scores = dpg_rows(result["reviews"], result.get("tasks", {}).get(bench))
        else:
            if bench == "dpg_bench":
                print(f"{run} 缺少 DPG reviews，无法统计二级分类", file=sys.stderr)
            scores = task_rows(bench, result)
        rows.update({(bench, name): value for name, value in scores.items()})
    if not rows:
        print(f"{run} 下没有找到评测结果", file=sys.stderr)
    return rows


def print_table(runs, results, bench=None):
    keys = sorted(set().union(*results))
    if bench:
        keys = [key for key in keys if key[0] == bench]
    if not keys:
        raise SystemExit(f"所选目录中没有可比较的评测结果 {bench or ''}")
    table = [["Benchmark", "Metric", *(path.name for path in runs)]]
    for bench, metric in keys:
        table.append([bench, metric, *(rows.get((bench, metric), "-") for rows in results)])
    widths = [max(map(len, column)) for column in zip(*table)]
    for i, row in enumerate(table):
        if i == 1:
            print("  ".join("-" * width for width in widths))
        print("  ".join(value.ljust(width) if j < 2 else value.rjust(width)
                        for j, (value, width) in enumerate(zip(row, widths))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="运行目录或 metrics 下的评分目录，可传多个")
    parser.add_argument("--bench", help="只显示一个基准，例如 dpg_bench")
    args = parser.parse_args()
    print_table(args.runs, [read_run(path) for path in args.runs], args.bench)


if __name__ == "__main__":
    main()
