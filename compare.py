"""按运行目录对比已保存的评测结果，直接从 DPG reviews 统计逐题准确率。"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

from src.evaluation.summary import format_score, gedit_scores
from src.utils import atomic_path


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
    rows = {"Samples": (task["valid"], task["requested"]), "Score": task["score"]}
    for key, n in total.items():
        yes = correct[key]
        rows[key] = (yes / n if n else None, yes, n)
    return rows


def task_rows(bench, result):
    """展开 summary.json 中的语言、场景、编辑任务及各级评分维度。"""
    tasks = result["tasks"]
    rows = {}
    if bench == "gedit":
        overall = result.get("overall") or gedit_scores(tasks.values())
        rows["Samples"] = (overall["valid"], overall["requested"])
        rows["Score"] = overall["score"]
        for name in ("SC", "PQ"):
            rows[name] = overall[name]

    for group, task in tasks.items():
        prefix = "" if group == bench else f"{group}/"
        rows[prefix + "Samples"] = (task["valid"], task["requested"])
        rows[prefix + "Score"] = task["score"]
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
                # 只有 summary 时能读到准确率，无法还原逐题计数。
                rows["category_broad/" + name] = (metric["score"], None, None)
                continue
            if name != "Score":
                rows[prefix + name] = metric["score"]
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
                    rows[f"{prefix}{subset}/{name}"] = value["score"]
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
                rows[bench, f"LPIPS ({lpips['net']})"] = lpips["mean"]
            if "clip" in result:
                rows[bench, "CLIP cosine"] = result["clip"]["mean_cosine"]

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


def format_cell(metric, value):
    if metric.endswith("Samples"):
        valid, requested = value
        return f"{valid}/{requested}"
    if metric.startswith(("category_broad/", "category_detailed/")):
        accuracy, correct, total = value
        text = f"{accuracy:.2%}" if accuracy is not None else "N/A"
        return f"{text} ({correct}/{total})" if total is not None else text
    if metric.startswith(("LPIPS (", "CLIP cosine")):
        return f"{value:.6f}"
    return format_score(value)


def print_table(header, keys, results):
    table = [header]
    for bench, metric in keys:
        key = (bench, metric)
        cells = [format_cell(metric, rows[key]) if key in rows else "-" for rows in results]
        table.append([bench, metric, *cells])
    widths = [max(map(len, column)) for column in zip(*table)]
    for i, row in enumerate(table):
        if i == 1:
            print("  ".join("-" * width for width in widths))
        print("  ".join(value.ljust(width) if j < 2 else value.rjust(width)
                        for j, (value, width) in enumerate(zip(row, widths))))


def export_rows(keys, results):
    """计数和比例各占一行，保留数值供表格计算。缺失值留空。"""
    for bench, metric in keys:
        values = [rows.get((bench, metric)) for rows in results]
        if metric.endswith("Samples"):
            fields = ("valid", "requested")
        elif metric.startswith(("category_broad/", "category_detailed/")):
            fields = ("accuracy", "correct", "total")
        else:
            yield [bench, metric, *values]
            continue
        for i, field in enumerate(fields):
            cells = [value[i] if value is not None else None for value in values]
            yield [bench, f"{metric}/{field}", *cells]


def write_excel(path, header, keys, results):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
    except ImportError:
        raise SystemExit("导出 .xlsx 需要先安装 openpyxl，请运行 python -m pip install openpyxl") from None

    book = Workbook()
    sheet = book.active
    sheet.title = "Comparison"
    sheet.freeze_panes = "C2"
    sheet.append(header)
    for row in export_rows(keys, results):
        sheet.append(row)
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.data_type = "s"
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="234664")
    for column in sheet.columns:
        width = max(len(str(cell.value)) for cell in column)
        sheet.column_dimensions[column[0].column_letter].width = max(14, width + 5)

    worse_font = Font(bold=True, color="FFFF0000")
    for _, label, reference, *methods in sheet.iter_rows(min_row=2):
        metric = label.value
        # 样本数和题数只用于核对统计范围，不判断优劣。
        if metric.endswith(("/valid", "/requested", "/correct", "/total")):
            continue
        if metric.endswith("/accuracy"):
            number_format = "0.00%"
        elif metric.startswith(("LPIPS (", "CLIP cosine")):
            number_format = "0.000000"
        else:
            number_format = "0.0000"
        reference.number_format = number_format
        baseline = reference.value
        lower_is_better = metric.startswith("LPIPS (")
        for cell in methods:
            cell.number_format = number_format
            if baseline is None or cell.value is None:
                continue
            worse = cell.value > baseline if lower_is_better else cell.value < baseline
            if worse:
                cell.font = worse_font

    with atomic_path(path) as temp:
        book.save(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="运行目录或 metrics 下的评分目录，第一个作为基线")
    parser.add_argument("--bench", help="只显示一个基准，例如 dpg_bench")
    parser.add_argument("--output", type=Path, help="导出 Excel 文件，标红加粗比基线差的分数")
    args = parser.parse_args()
    if args.output and args.output.suffix.lower() != ".xlsx":
        parser.error("--output 请指定 .xlsx 文件")

    results = [read_run(path) for path in args.runs]
    keys = sorted(set().union(*results))
    if args.bench:
        keys = [key for key in keys if key[0] == args.bench]
    if not keys:
        raise SystemExit(f"所选目录中没有可比较的评测结果 {args.bench or ''}")
    header = ["Benchmark", "Metric", *(path.name for path in args.runs)]
    print_table(header, keys, results)

    if args.output:
        write_excel(args.output, header, keys, results)
        print(f"已导出 {args.output}")


if __name__ == "__main__":
    main()
