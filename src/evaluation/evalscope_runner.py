"""在已生成的图片上复用 EvalScope 的基准评分、裁判提示词和汇总规则。"""
import re
from collections import defaultdict
from dataclasses import replace

from evalscope import TaskConfig, run_task
from evalscope.api.benchmark import Text2ImageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.judge import OutputContract
from evalscope.api.messages import ChatMessageUser
from evalscope.api.registry import BENCHMARK_REGISTRY, register_benchmark
from evalscope.benchmarks.image_edit.gedit.gedit_adapter import GEditAdapter
from evalscope.benchmarks.text2image.dpg_bench_adapter import DPGBenchAdapter

from src.artifacts import write_jsonl


class FinalAnswerContract(OutputContract):
    def parse(self, response):
        # 部分 Qwen 服务把思考和答案放在同一字段，只用单独一行的 </think> 分隔。
        parts = re.split(r"(?m)^[ \t]*</think>[ \t]*\r?$", response or "", maxsplit=1)
        return super().parse(parts[-1])


def use_final_answer(definition):
    for case in definition.cases:
        case.output_contract = FinalAnswerContract(**case.output_contract.model_dump())
    return definition


# 上游 DPG 的 record_to_sample 会丢弃 image_path，改用基础适配器读取已生成的图片。
@register_benchmark(replace(BENCHMARK_REGISTRY["dpg_bench"], name="dpg_bench_offline"))
class OfflineDPG(DPGBenchAdapter):
    def record_to_sample(self, record):
        return Text2ImageAdapter.record_to_sample(self, record)

    def judge_definition(self, context):
        return use_final_answer(super().judge_definition(context))


@register_benchmark(replace(BENCHMARK_REGISTRY["gedit"], name="gedit_offline"))
class OfflineGEdit(GEditAdapter):
    def record_to_sample(self, record):
        # 原生 SC 裁判读取 metadata 中的 input_image、instruction 和 image_path。
        return Sample(input=[ChatMessageUser(content=record["instruction"])],
                      subset_key=record["task_type"], metadata=record)

    def judge_definition(self, context):
        return use_final_answer(super().judge_definition(context))


def task_scores(bench, rows, out, scorer, workers):
    dataset = {"gedit": "gedit_offline", "dpg_bench": "dpg_bench_offline"}.get(bench, bench)
    by_group = defaultdict(list)
    for row in rows:
        language = row["subset"].split("/")[0]
        group = language if bench in {"gedit", "qwen_image_bench"} else bench
        by_group[group].append(row)
    results = {}
    for group, records in by_group.items():
        folder = out / bench / group
        inputs = folder / "inputs"
        by_subset = defaultdict(list)
        for row in records:
            item = {"id": row["id"], "prompt": row["prompt"], "image_path": row["image_path"]}
            if bench == "gedit":
                item.update(input_image=row["source_image_path"], instruction=row["prompt"],
                            instruction_language=group, task_type=row["subset"].split("/")[1])
            elif bench == "dpg_bench":
                item["questions"] = row["questions"]
            elif bench == "qwen_image_bench":
                item.update(ID=int(row["source_id"]), dims_en=row["dims_en"])
            else:
                item.update(text=row["text"], category=row["category"])
            subset = "default" if bench in {"gedit", "qwen_image_bench"} else row["subset"]
            by_subset[subset].append(item)
        for subset, items in by_subset.items():
            write_jsonl(inputs / f"{subset}.jsonl", items)
        options = {"local_path": str(inputs), "subset_list": list(by_subset)}
        judge = {}
        if bench == "longtext_bench":
            options["metric_list"] = [{"LongTextScore": {
                "model": scorer["model_id"], "api_url": scorer["api_url"],
                "generation_config": scorer["generation_config"],
            }}]
        else:
            judge = {"strategy": "llm", "models": [scorer]}
            if bench == "gedit":
                options.update(subset_list=sorted({r["subset"].split("/")[1] for r in records}),
                               extra_params={"language": group})
            elif bench == "qwen_image_bench":
                options["extra_params"] = {"language": group}
        config = TaskConfig(model_id="saved-images", eval_type="mock_llm", datasets=[dataset],
                            dataset_args={dataset: options}, judge=judge, eval_batch_size=workers,
                            work_dir=str(folder), no_timestamp=True)
        report = run_task(config)[dataset]
        results[group] = {
            "requested": len(records), "valid": report.num, "score": report.score,
            "metrics": [
                {"name": metric.identity.name, "dimensions": metric.identity.dimensions,
                 "score": metric.score, "valid": metric.num,
                 "subsets": {s.name: {"valid": s.num, "score": s.score} for category in metric.categories
                             for s in category.subsets if not s.is_aggregate}}
                for metric in report.metrics
            ],
            "execution": report.execution_summary.model_dump() if report.execution_summary else None,
            "judge_summary": report.judge_summary.model_dump(mode="json") if report.judge_summary else None,
        }
    return results
