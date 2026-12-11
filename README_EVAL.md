# DiffusionQuant 离线评测

用 EvalScope 对推理目录中 `samples.jsonl` 列出的图片评分。同一张图可同时参与专项评分和配对 LPIPS。项目环境安装和出图流程见[推理说明](README_INFER.md)。

## 基准与专项分数

| 基准 | 专项分数 |
| --- | --- |
| DPG-Bench | 按问题依赖计分的 DPG Score 和各类问题得分 |
| LongText-Bench | 英文单词、中文字符匹配得分，按语言汇总 |
| GEdit-Bench | 语义一致性（SC）、感知质量（PQ）和两者的几何平均分，保留语言和编辑类型 |
| Qwen-Image-Bench | Q-Judger 按样本适用维度评估质量、美学、图文对齐、现实保真与创意，满分 100 |

基准名称和评分口径见 [DPG-Bench](https://evalscope.readthedocs.io/en/latest/benchmarks/dpg_bench.html)、[LongText-Bench](https://evalscope.readthedocs.io/en/latest/benchmarks/longtext_bench.html)、[GEdit-Bench](https://github.com/stepfun-ai/Step1X-Edit/blob/main/GEdit-Bench/EVAL.md) 和 [Qwen-Image-Bench](https://github.com/QwenLM/Qwen-Image-Bench)。

## 运行评测

在评测脚本里把 `--run-dir` 改成推理打印的目录，按本次指标填写下面的路径。评量化图时，启用 `--reference-dir` 指向同条件的浮点运行。保存后直接执行 `scripts/run_evaluation.sh`。[评测脚本](scripts/run_evaluation.sh)

| 评测脚本参数 | 本地路径指向什么 |
| --- | --- |
| `--lpips-backbone` | 评测机上的 torchvision 特征网络权重文件 |
| `--lpips-calibration` | 评测机上与该网络配套的 LPIPS v0.1 校准权重文件 |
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

配对 LPIPS 默认在 CPU 使用 AlexNet。在脚本中选择特征网络，并填写对应两个文件的实际路径。校准文件可直接指向本地安装的 `lpips` 包里的 `weights/v0.1/`。

| `--lpips-net` | `--lpips-backbone` 对应文件 | `--lpips-calibration` 对应文件 |
| --- | --- | --- |
| `alex` | `alexnet-owt-7be5be79.pth` | `v0.1/alex.pth` |
| `squeeze` | `squeezenet1_1-b8a52dc0.pth` | `v0.1/squeeze.pth` |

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

结果写入 `<run-dir>/metrics/<本次评分目录>/summary.json`，包含各基准的分数、有效样本数和本次使用的评分模型路径。配对明细在 `lpips.jsonl`。EvalScope 的逐样本 reviews 可追溯 DPG 问答、LongText 转录和 GEdit 裁判结果。浮点运行已完成同样本、同裁判的专项评分时，候选报告还会给出专项分数差值（候选减浮点）。
