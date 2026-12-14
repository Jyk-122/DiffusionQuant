# DiffusionQuant 推理

用 Qwen-Image-2.1-Turbo 生成浮点对照图和量化实验图。按当前 [子集配额](configs/subsets.json) 运行全部四个基准时，每组配置每个种子生成 **280 张图**。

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
| DPG-Bench | 1,065 条英文提示词，14,392 个原子问题 | `default` 64 条 |
| LongText-Bench | 英文、中文各 160 条 | 每种语言 8 个场景各 4 条，共 64 条 |
| GEdit-Bench | 606 个编辑案例，每个有中、英文指令 | 22 个语言和任务组合各取 4 条，共 88 条 |
| Qwen-Image-Bench | 1,000 条双语提示词 | `cn`、`en` 各 32 条 |

编辑 [configs/subsets.json](configs/subsets.json)，或用 `--subsets` 指定另一份文件。例如下面的配置每个种子生成 10 张。

```json
{
  "dpg_bench": {"default": 2},
  "longtext_bench": {"en": 2, "zh": 1},
  "gedit": {"en/subject-add": 1, "cn/text_change": 2},
  "qwen_image_bench": {"cn": 1, "en": 1}
}
```

省略或设为 0 的子集会跳过，请求条数超过实际容量会报错。DPG 的问题类型可以重叠，抽样单位是 `default` 里的提示词。GEdit 的配额按“指令语言/编辑类型”分别生效，中文指令的键是 `cn`。固定 `--sample-seed` 时，扩大某个子集的配额会保留原先选中的样本。`--seeds 42 43` 则为每条样本生成两张图。

Qwen 的官方划分是 `default`，每个 ID 同时提供中文和英文提示词。本项目允许分别设置中、英文配额，每种语言按提示词是否带现实保真、创意标签轮流抽样。一张图可覆盖多个评分维度。单独生成这个基准时传入 `--bench qwen_image_bench`。

### LongText 按语言和场景抽样

在 `configs/subsets.json` 中，`en`、`zh` 各自可以填总条数，也可以按场景指定条数。填总数时，在场景和长短档之间轮流抽样。填场景时，只抽列出的场景，每个场景内仍轮流取短文本和长文本。以下配置只选三个场景，每种语言仍取 32 条。

```json
{
  "longtext_bench": {
    "en": {"poster": 11, "dialogue": 11, "slide": 10},
    "zh": {"poster": 11, "dialogue": 11, "slide": 10}
  }
}
```

配额在推理时生效。评分时沿用 `samples.jsonl` 里的语言（`subset`）和场景（`category`）。在[官方数据集](https://huggingface.co/datasets/X-Omni/LongText-Bench)上，固定抽样种子时，默认每种语言每个场景取 4 条，与原来的 `{"en": 32, "zh": 32}` 选出的样本和顺序相同。调整配额后做 LPIPS 时，浮点参考需覆盖量化运行中的所有样本。

## 生成浮点对照

在推理脚本开头的 `args` 中填写本地模型和数据路径，设置设备、去噪步数和种子，保存后直接运行。[推理脚本](scripts/run_baseline.sh)

```bash
scripts/run_baseline.sh
```

`--model` 指向完整的本地 Diffusers 模型目录，默认是 `/models/Qwen-Image-2.1-Turbo`。每份权重各存一个目录，运行时传入对应路径。

脚本里的 `--num-inference-steps 8` 使用 checkpoint 的完整 sigma 序列。测 4 步时把这一行改成 `--num-inference-steps 4`。单次运行也可从命令行覆盖，例如 `scripts/run_baseline.sh --num-inference-steps 4`。改变步数时，代码沿原序列到终点 0 的步序做线性插值。8 步改为 4 步时取原序列的第 1、3、5、7 项，调度器负责追加终点。[Qwen Turbo 采样说明](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo#sampling)

默认是 FP16、1024 分辨率、单图推理和 CFG 1。文生图使用正方形画布，编辑使用与原图宽高比匹配的画布。Norm 采用 FP32，attention 使用 PyTorch math SDPA。脚本默认使用第 0 张卡，也可以通过 `CUDA_VISIBLE_DEVICES=1 scripts/run_baseline.sh` 选择 GPU。可用 `--bench gedit` 单独运行编辑基准。

## 运行量化实验

[量化脚本](scripts/run_quant.sh) 复用 [浮点脚本](scripts/run_baseline.sh) 的模型路径、数据、采样设置和设备，单独指定量化参数与输出前缀。默认一次运行两个组件，只有选中范围内的 Linear 会量化。视觉分支、Embedding、Norm、`lm_head`、VAE 和全部卷积保持原有浮点计算。

| 组件 | 权重格式 | 权重 group size | 激活格式 | 激活分块 (M, K) |
| --- | --- | --- | --- | --- |
| `text_encoder` 的 `model.language_model.layers.*` | Q8_0 | 128 | Q8_0 | (1, 128) |
| `dit` 的 `transformer_blocks.*` | Q4_0 | 128 | Q8_0 | (64, 128) |

`--components` 只启用列出的组件，未选组件的参数会被忽略。两个组件分别使用 `--text-encoder-` 与 `--dit-` 前缀。权重格式可选 `q4_0`、`q8_0` 或 `fp16`，激活格式可选 `q8_0` 或 `fp16`。`fp16` 表示关闭相应模拟并沿用 `--dtype`。直接调用 `generate.py` 时，省略 `--components` 会按指定的格式或文件启用量化，省略全部量化参数即为浮点基线。

```bash
# 两个组件均按脚本配置，覆盖所有配置了配额的基准
scripts/run_quant.sh

# 只量化 DiT 权重，单测 DPG
scripts/run_quant.sh --components dit --dit-activation-format fp16 --bench dpg_bench

# 只量化文本编码器激活，单测编辑
scripts/run_quant.sh --components text_encoder --text-encoder-weight-format fp16 --bench gedit

# 两个组件一起测，把文本编码器改成 W4A8，DiT 沿用脚本配置
scripts/run_quant.sh --text-encoder-weight-format q4_0 --text-encoder-group-size 32 \
    --text-encoder-activation-block-shape 1 32 --run-dir outputs/runs/text_g32_dit_g128
```

权重在加载后按层分批做一次 QDQ，所有样本和去噪步复用。激活在每次 Linear 前向时依据当次输入做 QDQ。两者都通过浮点算子推理。分块宽度 K 必须整除各目标层的输入宽度，激活尾行按每个样本独立补零。

### 读取已有量化权重

可以用 `--text-encoder-weight-path` 或 `--dit-weight-path` 加载独立组件。传入 safetensors 文件路径，逐层格式与分块由同目录的 [quantization_manifest.json](DESIGN.md#三个组件独立量化保存和加载) 决定。当前只支持未打包的 Q4_0、Q8_0 逻辑码和 FP16 scale。对同一个组件，使用文件时需将脚本里的在线权重格式设为 `fp16`，激活仍可单独设置。

```bash
scripts/run_quant.sh --components dit --dit-weight-format fp16 \
    --dit-weight-path outputs/weights/transformer/q4_g32/transformer.safetensors
```

## 输出与配对

- `outputs/shared/<bench>/noise/` 保存每个样本、种子和尺寸的初始 latent（CPU FP32 safetensors）。首次生成时写入，以后的运行直接读取该张量并传给管线。GEdit 选中的原图保存在 `outputs/shared/gedit/inputs/`。
- 推理时，`--run-dir outputs/runs/baseline` 会新建并打印形如 `outputs/runs/baseline_20261211-09-30-05/` 的目录。量化实验可按方法名传入 `--run-dir outputs/runs/w4a8`。相同方法在同一秒创建多个目录时，后续目录依次加 `-2`、`-3`。
- 每个运行目录里的 `model_config.json` 保存本地权重路径、`model_index.json` 和各组件 JSON 配置的内容。`inference_config.json` 保存本次使用的设备、精度、分辨率、步数、sigma 序列、CFG、种子和实际选中的子集配额。`quantization` 字段按组件保存生效配置、重建权重键或文件指纹、激活 hook 每层调用次数。DiT 在记录中使用管线组件名 `transformer`。
- 出图写入本次目录的 `images/`。全部生成成功后写出 `samples.jsonl`，记录图片、提示词、种子、宽高、公共噪声路径和 SHA-256，编辑样本另含原图路径和 SHA-256。不同方法共用同一个 `--shared-dir`。将结果移到另一台机器时保留 `runs/` 与 `shared/` 的相对位置。

评分时将推理打印的目录传给 `--run-dir`，配对时再传 `--reference-dir`。两次运行的采样设置应一致，量化参数不参与 `sampling_id` 计算。[离线评测说明](README_EVAL.md)

```bash
scripts/run_evaluation.sh --run-dir outputs/runs/quant_YYYYMMDD-HH-MM-SS \
    --reference-dir outputs/runs/baseline_YYYYMMDD-HH-MM-SS
```
