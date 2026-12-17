# DiffusionQuant 离线评测

用 EvalScope 对推理目录中 `samples.jsonl` 列出的图片评分。同一张图可同时参与专项评分和配对 LPIPS。项目环境安装和出图流程见[推理说明](README_INFER.md)。

## 基准与专项分数

| 基准 | 专项分数 |
| --- | --- |
| DPG-Bench | 按问题依赖计分的 DPG Score 和各类问题得分 |
| LongText-Bench | 英文单词、中文字符匹配得分，按语言汇总 |
| GEdit-Bench | 语义一致性（SC）、感知质量（PQ）和综合得分（Score），合并中英文样本汇报 |
| Qwen-Image-Bench | Q-Judger 按样本适用维度评估质量、美学、图文对齐、现实保真与创意，满分 100 |

基准名称和评分口径见 [DPG-Bench](https://evalscope.readthedocs.io/en/latest/benchmarks/dpg_bench.html)、[LongText-Bench](https://evalscope.readthedocs.io/en/latest/benchmarks/longtext_bench.html)、[GEdit-Bench](https://github.com/stepfun-ai/Step1X-Edit/blob/main/GEdit-Bench/EVAL.md) 和 [Qwen-Image-Bench](https://github.com/QwenLM/Qwen-Image-Bench)。

## 运行评测

在评测脚本里把 `--run-dir` 改成推理打印的目录，按本次指标填写下面的路径。评量化图时，启用 `--reference-dir` 指向同条件的浮点运行。保存后直接执行 `scripts/run_evaluation.sh`。[评测脚本](scripts/run_evaluation.sh)

| 评测脚本设置 | 本地路径指向什么 |
| --- | --- |
| `--clip-model` | 评测机上的 CLIP 目录，含权重、模型配置、分词器和图像处理器配置 |
| `--judge-model` | DPG、LongText、GEdit 共用的视觉裁判在服务端的权重目录 |
| `--qwen-judge-model` | Qwen-Image-Bench 专用 Q-Judger 在服务端的权重目录 |

LPIPS 和 CLIP 只在选中对应指标时读取权重。两个视觉裁判由 vLLM 从各自的目录加载，评测脚本把该路径作为模型名发给对应服务。更换裁判权重时，用新目录启动服务，并把脚本里的模型名改成同一路径。

以下命令行示例用 `BASELINE_RUN` 指向浮点运行目录。在运行评测脚本的终端中设置一次即可。

```bash
BASELINE_RUN=outputs/runs/baseline_20261211-09-30-05  # 换成浮点推理实际打印的目录
```

### DPG-Bench、LongText-Bench 和 GEdit-Bench

专项指标使用本地、兼容 OpenAI Chat Completions 的多模态服务。卡资源有限时可分两批评分。先释放生成模型，启动用于 DPG、LongText 和 GEdit 的裁判。默认使用 Qwen2.5-VL-7B-Instruct，GEdit 要求服务能在同一请求中接收两张图。以已安装 vLLM 的独立环境为例。

```bash
JUDGE_MODEL=/models/Qwen2.5-VL-7B-Instruct
vllm serve "$JUDGE_MODEL" --served-model-name "$JUDGE_MODEL" --limit-mm-per-prompt '{"image":2}'
```

在项目环境运行下面的脚本。服务地址和模型可通过 `--judge-url`、`--judge-model` 设置，需要认证时设置 `EVALSCOPE_API_KEY`。可通过 `--judge-revision` 记录实际部署的权重版本。在浮点和候选运行之间固定裁判版本及服务配置，即可用同一批小样本比较分数。

```bash
scripts/run_evaluation.sh --run-dir "$BASELINE_RUN" --bench dpg_bench longtext_bench gedit
```

DPG 和 GEdit 使用裁判最终返回的 JSON 计分。若回答正文中有单独一行 `</think>`，评分器取其后的完整回答，按 EvalScope 原有规则校验。逐条裁判回复在本次评分目录的 `dpg_bench/dpg_bench/reviews/saved-images/` 和 `gedit/<语言>/reviews/saved-images/` 下。只重评这两项时，对已有推理目录运行 `scripts/run_evaluation.sh --run-dir "$BASELINE_RUN" --bench dpg_bench gedit --metrics tasks`。

### Qwen-Image-Bench

Qwen-Image-Bench 使用专用的 **Q-Judger（27B）**。第一批评分结束后可释放 7B 裁判，在可容纳 Q-Judger 的设备上提供服务。下面的推理服务和评分命令分别在服务环境和项目环境运行。已有局域网服务可直接传入 `--qwen-judge-url`，版本标记用 `--qwen-judge-revision`。评分器保留每条提示词的官方维度标注，只向裁判发送本次生成图和对应检查表。[官方裁判与推理设置](https://github.com/QwenLM/Qwen-Image-Bench#inference-parameters)

```bash
QWEN_JUDGE_MODEL=/models/Qwen-Image-Bench
vllm serve "$QWEN_JUDGE_MODEL" --port 8001 --served-model-name "$QWEN_JUDGE_MODEL" \
  --reasoning-parser qwen3 --max-model-len 16384
```

```bash
scripts/run_evaluation.sh --run-dir "$BASELINE_RUN" --bench qwen_image_bench
```

## 配对 LPIPS

评分直接调用当前环境里的 `lpips.LPIPS`。脚本默认在 CUDA 上使用 AlexNet，可用 `--lpips-net squeeze` 切换到 SqueezeNet，或用 `--device cpu` 在 CPU 上计算。

候选运行写好同格式的清单和图片后，指定浮点运行目录即可。两个服务均就绪时可一次评完四个基准。分批评分时沿用上面的 `--bench` 参数，只算四个基准的 LPIPS 时无需启动视觉裁判。

```bash
CANDIDATE_RUN=outputs/runs/w4a8_20261211-10-15-22  # 换成量化推理实际打印的目录
scripts/run_evaluation.sh --run-dir "$CANDIDATE_RUN" --reference-dir "$BASELINE_RUN"
scripts/run_evaluation.sh --run-dir "$CANDIDATE_RUN" --reference-dir "$BASELINE_RUN" --metrics lpips
```

LPIPS 对所有选中的样本逐张计算。GEdit 比较同一原图、编辑指令和初始噪声下的两张**编辑输出**。评分前校验样本身份、提示词、种子、尺寸、噪声摘要、采样配置和编辑原图摘要。

## DPG 的 CLIP 分数

DPG 如还需整体图文匹配分，在脚本中填好 `--clip-model` 后启用 `clip`。报告给出英文图文余弦相似度和受上下文长度限制而截断的提示词条数。

```bash
scripts/run_evaluation.sh --run-dir "$BASELINE_RUN" --bench dpg_bench --metrics clip
```

## 评分结果

评测结束后，终端会汇总本次选中的基准和指标。EvalScope 行的 `Samples` 是有效样本数/请求样本数，`Score` 保留各基准的原始分值。若浮点参考已有同样本、同裁判的评分，`vs FP` 显示候选分数减浮点分数。缺分显示 `N/A`，评分不完整的组会标记为“未完成”。

GEdit 在“评测汇总”中合为一行，在“主要分项”中按 `gedit/en` 和 `gedit/cn` 分行列出 `SC`、`PQ` 和 `Score`。各项按有效样本数加权汇总，其中 `Score` 先逐图计算 `√(SC × PQ)`，再取平均。Qwen-Image-Bench 仍按语言分行。

`summary.json` 的 `benchmarks.gedit.overall` 保存合并后的 `score`、`SC`、`PQ`、`valid` 和 `requested`。`benchmarks.gedit.tasks` 保留各语言的原始结果。读取旧报告时，汇总脚本会用各语言结果计算合并分数，原文件保持不变。

启用 LPIPS 或 CLIP 时，表中也会显示均分和对应的配对数或图片数。逐对 LPIPS 分数在 `lpips.jsonl`，逐样本裁判记录在各基准的 `reviews/` 下。

结果保存在 `<run-dir>/metrics/<本次评分目录>/summary.json`。查看已完成的评测时，把终端打印的文件路径或其所在目录传给[汇总脚本](src/evaluation/summary.py)，无需加载模型或重新评分。

```bash
python src/evaluation/summary.py "$BASELINE_RUN/metrics/<本次评分目录>/summary.json"
```

## 对比多次运行的分项

在 [run_compare.sh](scripts/run_compare.sh) 的 `args` 中每行填一个运行目录，顺序就是表格从左到右的列顺序。保存后执行 `scripts/run_compare.sh`。默认显示全部基准，只看 DPG 时可执行 `scripts/run_compare.sh --bench dpg_bench`。

**第一个目录是基线**。导出 Excel 时，后面每一列都与基线逐行比较。LPIPS 升高、其他分数或准确率降低时，对应单元格用红色粗体显示。比较使用未四舍五入的数值。分数相同、任一方缺分或该行记录的是计数时，保持原样。

导出前先安装 `openpyxl`，然后取消脚本中 `--output` 行的注释，或直接执行下面的命令。

```bash
python -m pip install openpyxl
scripts/run_compare.sh --output outputs/compare.xlsx
```

Excel 沿用目录顺序和 `--bench` 筛选。DPG 分类分为 `accuracy`、`correct`、`total` 三行，准确率显示为百分比。`Samples` 拆为 `valid` 和 `requested` 两行。缺失的值留空，有效题数为 0 时保留两个计数 0，准确率留空。

也可以在项目根目录直接调用 [compare.py](compare.py)。脚本只读已有评测文件，无需 GPU、裁判服务或 EvalScope 环境。

```bash
# 只看 DPG 各分类的准确率和正确题数/有效题数
python compare.py "$BASELINE_RUN" "$CANDIDATE_RUN" --bench dpg_bench

# 比较所有基准，也可用通配符选择多组量化结果
python compare.py "$BASELINE_RUN" outputs/runs/w4a8_*
```

每个运行目录下，脚本按 `metrics/` 中的时间戳分别选取各基准最近的专项评测、LPIPS 和 CLIP 结果。分批评测可以合并展示，同一基准多次重评只统计一次。要指定某次评测，直接把运行目录换成 `<run-dir>/metrics/<本次评分目录>`。

DPG 从同次评测的 `dpg_bench/dpg_bench/reviews/saved-images/*.jsonl` 读取逐题答案。每张图内用 `proposition_id` 匹配 `case_id`，按 `category_broad` 和 `category_detailed` 分别汇总。两级准确率都等于原始 `yes` 数除以有效的 `yes/no` 总数。整图被排除时，图内所有题都跳过。总分仍使用 EvalScope 的依赖修正结果。

例如 `category_detailed/count` 一行中的 `75.00% (9/12)` 表示 12 道有效计数题中有 9 道答对。`N/A (0/0)` 表示该类出现过但没有有效题，`-` 表示该列没有此项。`Samples` 是有效图片数/请求图片数。

其余指标从 `summary.json` 读取，包括 LongText 的语言和场景、GEdit 的语言和编辑任务、Qwen-Image-Bench 的语言和各级维度，以及已有的 LPIPS 和 CLIP 分数。各列按本次评测的有效样本独立统计。
