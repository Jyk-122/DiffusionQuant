# DiffusionQuant 推理

用 Qwen-Image-2.1-Turbo 生成浮点对照图。按当前子集配额运行全部四个基准时，**93 条样本 × 1 个种子 = 93 张图**。

## 准备环境与数据

使用 Python 3.11 或更高版本，先安装与设备匹配的 PyTorch 和 torchvision，再安装项目依赖。

```bash
python -m pip install -r requirements.txt
export PYTHON="$(command -v python)"
```

将从 Hugging Face 或 ModelScope 下载的数据集分别放到 `--data-dir` 下对应的基准子目录，保留各自的文件名和目录结构。默认布局如下。

```text
datasets/dpg_bench/data/test.jsonl
datasets/longtext_bench/data/en/test.jsonl
datasets/longtext_bench/data/zh/test.jsonl
datasets/gedit/{state.json,dataset_info.json,data-*.arrow}
datasets/qwen_image_bench/qwen_image_bench_hf_v0518.jsonl
```

## 按子集设置预算

| 基准 | 完整规模 | 默认抽样 |
| --- | --- | --- |
| DPG-Bench | 1,065 条英文提示词，14,392 个原子问题 | `default` 10 条 |
| LongText-Bench | 英文、中文各 160 条 | `en`、`zh` 各 16 条 |
| GEdit-Bench | 606 个编辑案例，每个有中、英文指令 | `cn/tone_transfer` 取 1 条，其余语言和任务组合各取 2 条，共 43 条 |
| Qwen-Image-Bench | 1,000 条双语提示词 | `cn`、`en` 各 4 条 |

编辑 [configs/subsets.json](configs/subsets.json)，或用 `--subsets` 指定另一份文件。例如下面的配置每个种子生成 10 张。

```json
{
  "dpg_bench": {"default": 2},
  "longtext_bench": {"en": 2, "zh": 1},
  "gedit": {"en/subject-add": 1, "cn/text_change": 2},
  "qwen_image_bench": {"cn": 1, "en": 1}
}
```

省略或设为 0 的子集会跳过，请求条数超过实际容量会报错。DPG 的问题类型可以重叠，抽样单位是 `default` 里的提示词。LongText 在每种语言内轮流选取不同场景和长短档。GEdit 的配额按“指令语言/编辑类型”分别生效，中文指令的键是 `cn`。固定 `--sample-seed` 时，扩大某个子集的配额会保留原先选中的样本。`--seeds 42 43` 则为每条样本生成两张图。

Qwen 的官方划分是 `default`，每个 ID 同时提供中文和英文提示词。本项目允许分别设置中、英文配额，每种语言按提示词是否带现实保真、创意标签轮流抽样。一张图可覆盖多个评分维度。单独生成这个基准时传入 `--bench qwen_image_bench`。

## 生成浮点对照

在推理脚本开头的 `args` 中填写本地模型和数据路径，设置设备、去噪步数和种子，保存后直接运行。[推理脚本](scripts/run_baseline.sh)

```bash
scripts/run_baseline.sh
```

`--model` 指向完整的本地 Diffusers 模型目录，默认是 `/models/Qwen-Image-2.1-Turbo`。每份权重各存一个目录，运行时传入对应路径。

脚本里的 `--num-inference-steps 8` 使用 checkpoint 的完整 sigma 序列。测 4 步时把这一行改成 `--num-inference-steps 4`。单次运行也可从命令行覆盖，例如 `scripts/run_baseline.sh --num-inference-steps 4`。改变步数时，代码沿原序列到终点 0 的步序做线性插值。8 步改为 4 步时取原序列的第 1、3、5、7 项，调度器负责追加终点。[Qwen Turbo 采样说明](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo#sampling)

默认是 FP16、1024 分辨率、单图推理和 CFG 1。文生图使用正方形画布，编辑使用与原图宽高比匹配的画布。Norm 采用 FP32，attention 使用 PyTorch math SDPA。整个管线默认在 CUDA 上运行，可用 `--device cuda:1` 选择 GPU。可用 `--bench gedit` 单独运行编辑基准。

- `outputs/shared/<bench>/noise/` 保存每个样本、种子和尺寸的初始 latent（CPU FP32 safetensors）。首次生成时写入，以后的运行直接读取该张量并传给管线。GEdit 选中的原图保存在 `outputs/shared/gedit/inputs/`。
- 推理时，`--run-dir outputs/runs/baseline` 会新建并打印形如 `outputs/runs/baseline_20261211-09-30-05/` 的目录。量化实验可按方法名传入 `--run-dir outputs/runs/w4a8`。相同方法在同一秒创建多个目录时，后续目录依次加 `-2`、`-3`。
- 每个运行目录里的 `model_config.json` 保存本地权重路径、`model_index.json` 和各组件 JSON 配置的内容。`inference_config.json` 保存本次使用的设备、精度、分辨率、步数、sigma 序列、CFG、种子和实际选中的子集配额。
- 出图写入本次目录的 `images/`。全部生成成功后写出 `samples.jsonl`，记录图片、提示词、种子、宽高、公共噪声路径和 SHA-256，编辑样本另含原图路径和 SHA-256。不同方法共用同一个 `--shared-dir`。将结果移到另一台机器时保留 `runs/` 与 `shared/` 的相对位置。

评分时将推理打印的目录传给 `--run-dir`。[离线评测说明](README_EVAL.md)
