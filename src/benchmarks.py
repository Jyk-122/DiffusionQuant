"""读取本地评测集并按子集抽样。相同配额和采样种子产生相同的样本顺序。"""
import hashlib
import json
from collections import Counter, defaultdict, deque
from itertools import islice
from pathlib import Path

from src.utils import atomic_path, file_digest, fingerprint, read_jsonl


EDIT_TASKS = (
    "background_change", "color_alter", "material_alter", "motion_change", "ps_human",
    "style_change", "subject-add", "subject-remove", "subject-replace", "text_change", "tone_transfer",
)
SUBSETS = {
    "dpg_bench": {"default"},
    "longtext_bench": {"en", "zh"},
    "gedit": {f"{language}/{task}" for language in ("en", "cn") for task in EDIT_TASKS},
    "qwen_image_bench": {"cn", "en"},
}
QWEN_DATA_FILE = "qwen_image_bench_hf_v0518.jsonl"


def read_quotas(path):
    quotas = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(quotas, dict):
        raise ValueError("子集配额 JSON 的顶层必须是基准名称到子集配额的映射")
    for bench, groups in quotas.items():
        if bench not in SUBSETS or not isinstance(groups, dict):
            raise ValueError(f"未知基准或子集格式错误: {bench}")
        for subset, count in groups.items():
            if subset not in SUBSETS[bench]:
                raise ValueError(f"{bench} 不含子集 {subset}。可选: {sorted(SUBSETS[bench])}")
            counts = count.values() if bench == "longtext_bench" and isinstance(count, dict) else [count]
            if any(type(n) is not int or n < 0 for n in counts):
                raise ValueError(f"{bench}/{subset} 的配额必须为非负整数")
    return quotas


def prompt_records(bench, subset, folder):
    if bench == "dpg_bench":
        for row in read_jsonl(folder / "data/test.jsonl"):
            yield {"source_id": str(row["item_id"]), "prompt": row["prompt"], "questions": row["questions"]}
        return
    path = folder / "data" / subset / "test.jsonl"
    if not path.is_file():
        path = folder / ("text_prompts_zh.jsonl" if subset == "zh" else "text_prompts.jsonl")
    for row in read_jsonl(path):
        yield {**row, "source_id": str(row["prompt_id"])}


def qwen_records(folder, languages):
    by_language = defaultdict(list)
    # 官方 JSONL 还含已发布模型的裁判回答；逐行读取，只留下本实验需要的字段。
    with (folder / QWEN_DATA_FILE).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                for language in languages:
                    by_language[language].append({"source_id": str(row["ID"]), "prompt": row[f"prompt_{language}"],
                                                   "dims_en": row["dims_en"]})
    return by_language


def edit_catalog(folder):
    from datasets import load_from_disk

    dataset = load_from_disk(str(folder))
    # 抽样阶段只访问文本列，选中样本后才解码原图。
    catalog = dataset.select_columns(["key", "task_type", "instruction_language", "instruction"])
    return catalog, dataset.select_columns(["input_image"])


def sampling_order(rows, seed, bench, subset):
    groups = defaultdict(list)
    for row in rows:
        group = ()
        if bench == "longtext_bench":
            group = (row["category"], row["length"])
        elif bench == "qwen_image_bench":
            group = ("Real-world Fidelity" in row["dims_en"], "Creative Generation" in row["dims_en"])
        groups[group].append(row)
    salt = (seed, bench, subset)
    # 在各标注组合之间轮转，增加配额时保留已选前缀。
    queues = deque(
        deque(sorted(groups[g], key=lambda r: fingerprint([salt, r["source_id"]])))
        for g in sorted(groups, key=lambda g: fingerprint([salt, g]))
    )
    while queues:
        queue = queues.popleft()
        yield queue.popleft()
        if queue:
            queues.append(queue)


def sample_subset(rows, count, seed, bench, subset):
    if len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError(f"{bench}/{subset}: source_id 重复")
    ordered = sampling_order(rows, seed, bench, subset)
    if isinstance(count, int):
        if count > len(rows):
            raise ValueError(f"{bench}/{subset}: 请求 {count} 条，只有 {len(rows)} 条")
        yield from islice(ordered, count)
        return

    # LongText 仍按原来的语言和长短档顺序抽样，只跳过配额已满的场景。
    available = Counter(row["category"] for row in rows)
    for category, n in count.items():
        if n > available[category]:
            raise ValueError(f"{bench}/{subset}/{category}: 请求 {n} 条，只有 {available[category]} 条")
    remaining = count.copy()
    for row in ordered:
        category = row["category"]
        if remaining.get(category, 0):
            remaining[category] -= 1
            yield row


def select_samples(quotas, data_dir, shared_dir, seed):
    selected = []
    for bench, groups in quotas.items():
        active = {s: n for s, n in groups.items() if n}
        if not active:
            continue
        folder = data_dir / bench
        by_subset = None
        if bench == "gedit":
            catalog, images = edit_catalog(folder)
            by_subset = defaultdict(list)
            for index, item in enumerate(catalog):
                subset = f"{item['instruction_language']}/{item['task_type']}"
                if subset in active:
                    by_subset[subset].append({"source_id": str(item["key"]), "prompt": item["instruction"],
                                              "index": index})
        elif bench == "qwen_image_bench":
            by_subset = qwen_records(folder, active)
        for subset, count in active.items():
            if isinstance(count, dict) and not any(count.values()):
                continue
            rows = by_subset[subset] if by_subset is not None else list(prompt_records(bench, subset, folder))
            for row in sample_subset(rows, count, seed, bench, subset):
                row = dict(row, bench=bench, subset=subset)
                if bench == "gedit":
                    index = row.pop("index")
                    image = images[index]["input_image"].convert("RGB")
                    # 同一原图的中英文指令只需保存一份。旧实验的输入按内容寻址。
                    digest = hashlib.sha256(image.tobytes()).hexdigest()
                    source = shared_dir / bench / "inputs" / f"{image.width}x{image.height}-{digest}.png"
                    if not source.exists():
                        with atomic_path(source) as temp:
                            image.save(temp, format="PNG")
                    row["source_image_path"] = str(source.resolve())
                    row["source_sha256"] = file_digest(source)
                selected.append(row)
    return selected
