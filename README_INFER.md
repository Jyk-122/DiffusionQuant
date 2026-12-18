# DiffusionQuant 推理

用 Qwen-Image-2.1-Turbo 生成浮点对照图和量化实验图。按当前 [子集配额](configs/subsets.json) 运行全部四个基准时，每组配置每个种子生成 **280 张图**。

## 准备环境

使用 Python 3.11 或更高版本，先安装与设备匹配的 PyTorch 和 torchvision，再安装项目依赖。

```bash
python -m pip install -r requirements.txt
export PYTHON="$(command -v python)"
```

## 服务器单图推理

在项目根目录运行 [example.py](example.py)，只需本地模型和[量化配置](configs/qwen_image_2_1_turbo.example.yaml)。默认用 CUDA、FP16、512×512、8 步和 seed 42。模型路径与服务器脚本相同，可用 `--model` 覆盖。

```bash
python example.py
python example.py --mode baseline
python example.py --prompt "一只坐在窗台上的橘猫" --num-inference-steps 4
```

每次只生成一张图，写到 `outputs/example/quant.png` 或 `outputs/example/baseline.png`。同模式重跑会覆盖图片。固定 seed 和分辨率时使用相同的 CPU FP32 初始噪声。

单图和基准推理都用 [load_pipeline](src/inference/pipeline.py) 加载模型，按 YAML 重建一次权重并注册激活量化。启用激活量化后，`quantization["activation_calls"]` 中各层的计数从 0 开始，每次前向按当前输入量化并更新计数。生图结束后量化仍然生效。切换配置或运行浮点基线时，重新加载模型。

## 准备基准数据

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

[量化脚本](scripts/run_quant.sh) 复用 [浮点脚本](scripts/run_baseline.sh) 的模型、数据、采样设置和设备。服务器和 Mac 单图默认读取同一份 [量化 YAML](configs/qwen_image_2_1_turbo.example.yaml)。组件开关、权重格式、分组、激活格式和分块都在文件内设置。

```bash
# 直接运行默认 YAML
scripts/run_quant.sh

# 复制配置后可单独调整各组件，运行时指定新文件
cp configs/qwen_image_2_1_turbo.example.yaml configs/my_experiment.yaml
scripts/run_quant.sh --quant-config configs/my_experiment.yaml --bench dpg_bench
```

`text_encoder` 下的 `embed_tokens`、`language_model`、`visual` 以及顶层的 `dit`、`vae` 分别通过 `enabled` 开关量化。省略的部分保持浮点，已列出的部分默认启用。`text_encoder.enabled: false` 可一次关闭整个文本编码器的量化。`--mode baseline` 强制关闭全部量化。

### 词表权重量化

只测词表时，量化 YAML 只需保留以下内容。

```yaml
text_encoder:
  embed_tokens:
    enabled: true
    weight: {format: Q4_0, group_size: [1, 128]}
```

`embed_tokens` 对整张 `model.language_model.embed_tokens.weight` 做一次权重 QDQ 并写回。输入的 token ID 和查表输出均不做激活量化。`lm_head` 保持浮点。要复现未量化词表的实验，将 `embed_tokens.enabled` 设为 `false`，其余配置不变。

### 语言和视觉分支

示例配置同时开启两个分支。单独测视觉分支时，将下面的 YAML 保存到 `configs/my_experiment.yaml`，运行 `scripts/run_quant.sh --quant-config configs/my_experiment.yaml --bench gedit`。纯文生图不调用视觉分支。

```yaml
text_encoder:
  language_model:
    enabled: false
  visual:
    enabled: true
    weight: {format: Q4_0, group_size: [1, 128]}
    activation: {format: Q8_0, block_shape: [64, 128]}
```

`module_pattern` 相对于各自分支填写，可以是一个匹配模式或多个模式的列表。每个 Linear 只匹配一次，权重和激活使用相同的选层范围。

| 分支 | 默认量化的 Linear | 层数 |
| --- | --- | ---: |
| `language_model` | `layers.*` 中的注意力和 MLP 投影 | 252 |
| `visual` | 27 个视觉块各自的 `attn.qkv`、`attn.proj` 和 `mlp.linear_fc1`，以及 `merger` 和 `deepstack_merger_list` 的 8 层 | 89 |

视觉分支沿用 [Qwen 官方视觉 GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/blob/main/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf) 的权重选层范围，将 Q8_0 权重改为 Q4_0。27 个 `blocks.*.mlp.linear_fc2` 输入宽度为 4304，权重和输入均保持浮点。两种 merger 中的 `linear_fc2` 仍参与量化。输入激活沿用本项目的 Q8_0 设置，可独立改为 `fp16`。

旧 YAML 中直接写在 `text_encoder` 下的语言层参数移到 `text_encoder.language_model` 下，原来的 `model.language_model.layers.*` 改为 `layers.*`。只测语言层时，关闭或省略 `embed_tokens` 和 `visual`。

Linear 的 `weight.format` 可选 `Q4_0`、`Q8_0` 或 `fp16`，`activation.format` 可选 `Q8_0` 或 `fp16`。其中 `fp16` 表示关闭该项模拟并沿用 `--dtype`。例如只量化 DiT 权重，可以使用以下独立的 YAML。

```yaml
dit:
  weight: {format: Q4_0, group_size: 128}
  activation: {format: fp16}
```

DiT 默认匹配 `transformer_blocks.*`。Linear 的 `weight.group_size: [1, 128]` 表示每行每 128 个权重共用一个 scale，也可简写为 `128`。加载时每个匹配层的完整权重矩阵做一次 QDQ。启用 Q8_0 激活时，每次前向按 `activation.block_shape` 对输入做 QDQ。两者的块宽均须整除输入宽度。若没有匹配到 Linear，跳过该分支的量化。

### VAE 卷积量化

单测 VAE 时，将 [示例 YAML](configs/qwen_image_2_1_turbo.example.yaml) 中的 `text_encoder.enabled` 和 `dit.enabled` 设为 `false`，保持 `vae.enabled` 为 `true`。文生图只走 VAE 解码路径，带条件图的编辑也会经过编码路径。

```bash
scripts/run_quant.sh --run-dir outputs/runs/vae_w4a8
```

`vae.layers` 把相对 VAE 的模块名映射到 `vae.profiles` 下的配置名。行末注释为原始权重形状 `[Cout, Cin, Kh, Kw]`。要单独调整一层，新增 profile 并修改该层的引用。未列出的层保持浮点。

```yaml
vae:
  enabled: true
  module_type: Conv2d
  profiles:
    decoder_3x3:
      weight: {format: Q4_0, strategy: per_group_flatten_channel, group_size: 144}
      activation: {format: Q8_0, block_shape: [64, 144]}
  layers:
    decoder.conv_out: decoder_3x3  # [4, 144, 3, 3]
```

权重与激活可独立关闭。在相同 profile 内切换 `format` 即可保留其余分组参数。权重也可选 `Q8_0`。省略整个 `weight` 或 `activation` 时该项默认浮点。

| 实验 | weight.format | activation.format | 实际计算 |
| --- | --- | --- | --- |
| W16A16 | fp16 | fp16 | 原始卷积 |
| W4A16 | Q4_0 | fp16 | 加载时重建权重，沿用原始卷积 |
| W16A8 | fp16 | Q8_0 | 保留原权重，窗口展开后对激活做 QDQ，再做矩阵乘 |
| W4A8 | Q4_0 | Q8_0 | 使用一次性重建的权重，每次前向量化展开后的激活 |

开启卷积激活量化后，先完整展开 im2col，再沿 `M = Hout × Wout` 分批量化和计算。分批可以降低 QDQ 临时张量的显存开销。单张 1024×1024 图像在示例 VAE 解码器中，最大的 FP16 im2col 矩阵本身约占 5.06 GiB。

激活 `block_shape: [m, k]` 沿输出位置和归约轴分块。两维均为 16 的正整数倍，M 尾块独立补零，k 必须整除每个卷积组的 K。下表记 Cin 为组内输入通道数，K = Cin × Kh × Kw。

| 权重 strategy | 默认 K 顺序 | 权重共享范围 | 同时开启激活时的 k |
| --- | --- | --- | --- |
| `per_channel` | `(kh, kw, ic)` | 每个输出通道一个 scale，省略 G | 整除 K |
| `per_group_channel` | `(kh, kw, ic)` | 每 G 个输入通道共享所有核位置，G 整除 Cin | 整除 G，同一权重 scale 跨核位置复用 |
| `per_group_flatten_kernel` | `(ic, kh, kw)` | G 个元素，含完整空间核，G 整除 K | k = G，且为 Kh×Kw 的倍数 |
| `per_group_flatten_channel` | `(kh, kw, ic)` | 同一核位置连续 G 个元素，G 整除 Cin | k = G |

两种展平策略的 G 都须是 16 的倍数。默认从 `weight.strategy` 推导 K 顺序。W16A8 可以保留 strategy，也可以省略 weight 并在 profile 下直接填写 `layout: [ic, kh, kw]` 或 `layout: [kh, kw, ic]`。两者都省略时按 `(kh, kw, ic)` 排列。显式 layout 与 strategy 冲突时会报错。

示例的 `encoder.conv_in` 保持浮点。其余 87 层设置为 W4A8，激活 m=64，k 与各自展平的 G 相同。要比较两种排列，只改 `vae.profiles.decoder_3x3.weight.strategy`，这 39 层的 G 和 k 均可固定为 144。6 个 `time_conv` 沿用 `pointwise` 配置，单帧图像前向不会调用它们。

服务器在 `inference_config.json` 的 `quantization` 中记录 `weights.vae.layers`、`activation.vae.layers`、实际写回的 `weight_keys.vae` 及各层调用次数 `activation_calls`。仅开启激活时无需重建权重。

### 四种 Conv2d 分组对照

四份配置的词表权重均使用 Q4_0 分块 `[1, 128]`。语言分支、视觉分支和 DiT 的目标 Linear 使用 W4A8，G=128、激活块为 `[64, 128]`。VAE 仅保留 `encoder.conv_in` 为 FP16，其余 87 层使用 W4A8。下表列出激活块 `[64, k]` 的 k。`per_channel` 省略 G，另三种策略均取 G=k。

| 配置 | 1×1（18 层） | 编码器 3×3（29 层） | `decoder.conv_in` | 其余解码器 3×3（39 层） |
| --- | ---: | ---: | ---: | ---: |
| [per_channel](configs/conv2d_per_channel.yaml) | 32 | 96 | 64 | 144 |
| [per_group_channel](configs/conv2d_per_group_channel.yaml) | 32 | 96 | 64 | 144 |
| [per_group_flatten_channel](configs/conv2d_per_group_flatten_channel.yaml) | 32 | 96 | 64 | 144 |
| [per_group_flatten_kernel](configs/conv2d_per_group_flatten_kernel.yaml) | 32 | 144 | 144 | 144 |

前三组的激活排列和分块完全一致。`per_group_channel` 的 G 以输入通道计，3×3 卷积中每个权重 scale 覆盖 9G 个元素。按核展平时，3×3 的 k 必须同时是 9 和 16 的倍数，因此取 144。这会同时改变激活排列和其中 30 层的块宽。文生图只经过解码器，其中仅 `decoder.conv_in` 的块宽发生变化。

在项目根目录依次运行四组实验，输出目录按策略命名并自动追加时间戳。

```bash
for config in configs/conv2d_per_*.yaml; do
    name=$(basename "$config" .yaml)
    scripts/run_quant.sh --quant-config "$config" --run-dir "outputs/runs/$name" || break
done
```

## 输出与配对

- `outputs/shared/<bench>/noise/` 保存每个样本、种子和尺寸的初始 latent（CPU FP32 safetensors）。首次生成时写入，以后的运行直接读取该张量并传给管线。GEdit 选中的原图保存在 `outputs/shared/gedit/inputs/`。
- 推理时，`--run-dir outputs/runs/baseline` 会新建并打印形如 `outputs/runs/baseline_20261211-09-30-05/` 的目录。量化实验可按方法名传入 `--run-dir outputs/runs/w4a8`。相同方法在同一秒创建多个目录时，后续目录依次加 `-2`、`-3`。
- 每个运行目录里的 `model_config.json` 保存本地权重路径、`model_index.json` 和各组件 JSON 配置的内容。`inference_config.json` 保存本次使用的设备、精度、分辨率、步数、sigma 序列、CFG、种子和实际选中的子集配额。`quantization` 字段按管线模块路径保存生效配置、重建权重键、每层激活 QDQ 调用次数。词表单独记录为 `text_encoder.model.language_model.embed_tokens`，语言层和视觉层分别记录为 `text_encoder.model.language_model`、`text_encoder.model.visual`，DiT 记录为 `transformer`。
- 出图写入本次目录的 `images/`。全部生成成功后写出 `samples.jsonl`，记录图片、提示词、种子、宽高、公共噪声路径和 SHA-256，编辑样本另含原图路径和 SHA-256。不同方法共用同一个 `--shared-dir`。将结果移到另一台机器时保留 `runs/` 与 `shared/` 的相对位置。

评分时将推理打印的目录传给 `--run-dir`，配对时再传 `--reference-dir`。两次运行的采样设置应一致，量化参数不参与 `sampling_id` 计算。[离线评测说明](README_EVAL.md)

```bash
scripts/run_evaluation.sh --run-dir outputs/runs/quant_YYYYMMDD-HH-MM-SS \
    --reference-dir outputs/runs/baseline_YYYYMMDD-HH-MM-SS
```
