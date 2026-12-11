# DiffusionQuant 量化实验框架设计

DiffusionQuant 面向 Qwen-Image-2.1-Turbo 的 NPU 端侧部署。实验在端侧允许的格式和分组下，为每个权重张量选择 Q4_0 或 Q8_0，并分别衡量权重量化算法和运行时激活量化对生图质量的影响。最终交给部署同事的是通过质量评测的整数权重、解释权重布局的清单，以及配套的激活配置。

框架采用三个入口。`quantize.py` 从原始权重生成量化权重包。`generate.py` 用 Diffusers 加载权重，在实际前向计算中模拟量化并保存图片。`evaluate.py` 用 EvalScope 读取已有图片计算指标。同一个权重包可以比较多种激活策略，同一批图片也可以用多个指标反复评分。

## 模型范围与浮点基线

从 `QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1-Turbo", ...)` 装配完整 pipeline。实验范围包括 `transformer`（DiT）、`text_encoder`（Qwen3-VL）和 `vae`。三个组件均可独立设置策略。对照与候选使用同一份 Turbo 模型 revision、processor、scheduler 和相同的 sigma 序列。默认使用 checkpoint 自带的 8 个去噪步和 CFG 1。步数在 `scripts/run_baseline.sh` 的 `--num-inference-steps` 一行设置，每次运行记录实际传给管线的 sigma 序列。[Qwen Turbo 模型卡](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) · [pipeline 组件与采样配置](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/model_index.json)

`baseline.yaml` 关闭权重与激活的量化。用于归因的浮点对照和量化实验使用一致的矩阵乘计算设置、attention 后端和非矩阵乘精度。量化格式函数返回 FP16，Norm、Softmax 等非矩阵乘运算按 FP32 执行。如果另行报告官方默认 BF16 pipeline 的结果，单列其计算配置，以便区分改变浮点精度和引入量化各自的影响。

## 工程目录

开发根目录为 `DiffusionQuant/`，公共源码直接放在 `src/`。

```text
DiffusionQuant/
├── DESIGN.md
├── pyproject.toml
├── quantize.py                        # 选择算法，启动权重量化与导出
├── generate.py                        # 加载权重并按样本清单生图
├── evaluate.py                        # 对已有图片运行评测
├── configs/
│   ├── baseline.yaml
│   ├── w4a16.yaml
│   ├── w4a8_block64x128.yaml
│   └── mixed_precision.yaml
├── datasets/
│   ├── calibration.jsonl              # 供需要校准数据的算法使用
│   ├── eval_search.jsonl              # 筛选策略
│   └── eval_holdout.jsonl             # 评估选定策略
└── src/
    ├── config.py                      # 将组件默认值和逐张量覆盖解析成实际策略
    ├── checkpoint.py                  # 共用的 safetensors 与 manifest 读写
    ├── quantization/
    │   ├── formats/
    │   │   ├── q4_0.py                # 量化、反量化、4 位码打包和解包
    │   │   └── q8_0.py                # 量化和反量化
    │   └── algorithms/
    │       └── reference.py           # 基线算法，调用格式的参考量化实现
    ├── inference/
    │   ├── diffusers_runner.py        # 装配 pipeline、装入权重、执行生图
    │   ├── qwen_image_21.py           # 定位三个组件和需要专门接入的算子
    │   └── hooks.py                   # 在选定 Linear 上注册、移除激活量化 hook
    └── evaluation/
        └── evalscope_runner.py        # 将图片、参考图和样本元数据交给评分器
```

去噪轨迹分析是可选诊断。需要定位误差开始放大的步数时，`src/inference/trajectory_capture.py` 可以在生图时记录选定步的预测或 latent，`src/evaluation/trajectory_metrics.py` 再离线计算各步的相对误差或余弦相似度。

## 编码规范

- 按接口约定直接写正常的计算流程。变量和函数名要能说明用途，尽量减少嵌套，让读者能顺着代码看懂数据如何变化。
- 工程代码避免防御式编程，少写重复判空、形状检查和 `assert`。边界用例、整数码范围和反量化结果等校验放在测试文件中。
- 异常默认向上抛出，只有当前层有明确的处理办法时才写 `try/except`。
- 用简短的中文注释解释不容易从代码看出的约定，例如哪些元素共享一个 scale，或 Q4_0 的高低半字节分别对应哪些元素。

## 权重与激活共用的量化接口

每种格式各提供 `quantize(x, block_shape) -> (codes, scales)` 和 `dequantize(codes, scales, block_shape) -> FP16 张量`。`codes` 保留原始元素的逻辑顺序，`scales` 每个二维块一个值。函数按格式和布局解释数据，权重加载和激活模拟都调用同一个 `dequantize`。

```python
# 以 Q8_0 为例。权重码和 scale 来自权重包，block_shape 来自 manifest
w_fp16 = q8_0.dequantize(w_codes, w_scales, block_shape=(1, 128))

# hook 拿到当前算子的浮点输入。两次调用合起来就是激活 fake quant
a_codes, a_scales = q8_0.quantize(x, block_shape=(64, 128))
x_fp16 = q8_0.dequantize(a_codes, a_scales, block_shape=(64, 128))
```

### 二维分块和尾块

对算子实际使用的逻辑矩阵 `[M, K]`，`block_shape=(m, k)` 表示相邻 `m` 行、`k` 列共享一个 scale。对 Linear 权重而言，行是输出通道，列是输入通道。对 token 激活而言，行是当前输入中的 token，列是特征。高阶输入按对应算子的矩阵视图分块，反量化后恢复原形状。`(1, 32)`、`(1, 64)`、`(1, 128)` 均为单行内分组，`(64, 128)` 则跨行共享。整张矩阵、逐行、逐列共享分别对应 `(M, K)`、`(1, K)`、`(M, 1)`。

M 维不能被 `m` 整除时，**剩余行自成一个尾块，在每个 K 方向分组内共享一个 scale**。估计尾块的 scale 或校准误差时只使用实际元素。例如 `[150, 256]` 的矩阵采用 `(64, 128)` 时，行数分成 `64 + 64 + 22`，scale 形状为 `[3, 2]`。最后 22 个 token 在前、后 128 列各共享一个 scale。同一矩阵采用 `(1, 128)` 时，scale 形状为 `[150, 2]`。K 方向的端侧对齐要求留待引擎规范确认。

沿实际输入顺序分块，允许同一块里的文本与图像 token 共享 scale。两种模态已拼接时可以跨拼接处连续分块，分别经过两个投影时则各自处理该次调用收到的张量。把同一输入中的两种模态视作可以共同估计 scale，是本轮实验假设，其效果由生图评测判断。

### 格式的数值约定

`src/quantization/formats/` 中的 Q4_0、Q8_0 优先参考同事已验证过的 LLMQuant 同名实现，沿用其整数码映射、舍入方式、scale 存储精度和 Q4 打包顺序。在 LLMQuant `e008d35` 的本地 CPU 对照中，标准 `(1, 32)` 分组的测试样本与仓库自带的 GGML 库具有相同的编码字节、scale 字节和 FP32 重建位模式。本项目另行验证二维分块、M 尾块和最终的 FP16 输出转换。[LLMQuant Q4_0 实现](https://github.com/betacatZ/LLMQuant/blob/e008d3556a12f0eca94b559a0b5dba7db4a41ef4/quantization/llamacpp_py/formats/q4_0.py) · [LLMQuant Q8_0 实现](https://github.com/betacatZ/LLMQuant/blob/e008d3556a12f0eca94b559a0b5dba7db4a41ef4/quantization/llamacpp_py/formats/q8_0.py)

首版整数格式为 Q4_0 和 Q8_0。参考算法按下表生成整数码。其他算法可以优化最终码和 scale，但产物遵守同一格式的解码约定。参考路径在 FP32 中求 scale 和用于编码的倒数，将 scale 存为 FP16。反量化用**实际存储的 scale** 做 FP32 重建，最后转为 FP16。[GGML 参考量化与反量化代码](https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c)

| 格式 | 参考算法的编码规则 | 反量化 | 权重文件中的整数码 |
| --- | --- | --- | --- |
| Q4_0 | 取块内首个绝对值最大的带符号元素 `peak`，`d = peak / -8`。设 `inv` 为 scale 的倒数，`u = min(15, trunc(x * inv + 8.5))` 得到 0 到 15 的无符号码。`d` 可以为负 | `(u - 8) × d_stored` | 每个 `uint8` 装两个 4 位码，由 `q4_0.py` 内的 `pack` 和 `unpack` 处理 |
| Q8_0 | `d = absmax / 127`，归一化后舍入到整数，恰在中点时远离零。默认参考码范围为 `[-127, 127]` | `q × d_stored` | 每个元素一个 `int8`，按逻辑顺序保存 |

全零块按参考实现将编码用的倒数取为 0，反量化结果为零。激活模拟可直接使用逻辑整数码，Q4_0 权重在写文件时打包，加载时先解包，再调用同一个反量化函数。GGML 标准 Q4_0、Q8_0 的块宽为 32。本项目借用两者的数值规则，并在 manifest 中显式描述自定义布局，例如 `(1, 128)`。[GGML 块结构定义](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h)

Q8_0 的 FP16 输出有一个已复现的边界。给一个 32 元素块输入 `[65504, 0, …, 0]`，保存的 FP16 scale 为 `516`，首元素的整数码为 `127`。LLMQuant 和 GGML 都在 FP32 中重建为 `65532`，再用 PyTorch 转为 FP16 时得到 `inf`。端侧输出在此处是否饱和到有限值，需用相同输入对拍。

## 算法与实验策略

`quantize.py` 读取配置并调用 `algorithms/` 下选定的算法。`reference.py` 直接使用格式的默认量化规则，按块读取浮点权重即可运行。需要校准的算法自行决定采集哪些输入、输出或去噪时间步，以及如何做裁剪、误差最小化或学习舍入。统计类方法和 AutoRound 都是可接入的实例。成熟实现可提供优化方法，格式函数负责本项目的分块和重建语义。[AutoRound](https://github.com/intel/auto-round) · [DeepCompressor](https://github.com/nunchux-ai/deepcompressor)

每个算法在得到最终整数码和 scale 后发起导出，共用 `checkpoint.py` 写盘。经过优化的整数码会直接保留。切换权重算法或权重分块时，从同一原始浮点 checkpoint 开始。只改变激活策略时，直接复用已导出的权重包。

配置支持按组件设置默认值，再对指定层或具体张量覆盖。以下是同一实验的配置片段，字段用于说明策略如何表达。

```yaml
algorithm: reference
components:
  transformer:
    weight: {format: Q4_0, block_shape: [1, 128]}
    activation: {format: Q8_0, block_shape: [64, 128]}
overrides:
  - tensor: transformer.transformer_blocks.0.attn.to_q.weight
    weight: {format: Q8_0, block_shape: [1, 64]}
```

`text_encoder` 和 `vae` 也可独立配置。`W4A16` 表示量化选中的权重，激活使用浮点 FP16。`W4A8` 对选中算子的输入执行 Q8_0 量化与反量化（QDQ）。例如，选中 Q/K/V 投影层时，QDQ 作用在进入投影的浮点激活上。W4A8 和混合精度实验均默认关闭 attention 内部两次矩阵乘的激活 QDQ。权重 manifest 记录每个张量最终采用的规则，动态激活的 scale 在每次前向用当次输入计算。运行配置记录生成这些 scale 的规则和实际覆盖的算子。

## 权重文件与交付

`.safetensors` 保存数值张量。**选中量化的 weight 键保存整数码，每组 scale 另存为张量。保留浮点的参数按浮点张量保存。** `quantization_manifest.json` 描述如何找到并解释这些张量。建议按三个模型组件组织文件，便于独立量化、替换和定位误差。[Safetensors PyTorch 接口](https://huggingface.co/docs/safetensors/api/torch)

```text
outputs/
├── weights/<weight_id>/
│   ├── transformer.safetensors
│   ├── text_encoder.safetensors
│   ├── vae.safetensors
│   └── quantization_manifest.json
└── runs/<method>_<YYYYMMDD-HH-MM-SS>/
    ├── model_config.json              # 本地权重目录、管线和模型组件配置
    ├── inference_config.json          # 推理参数、种子和子集配额，量化时另记实际激活策略
    ├── samples.jsonl                  # 每幅图的标识、prompt、seed 和路径
    ├── images/
    └── metrics/                       # 离线评分与汇总
```

manifest 记录格式版本、基础模型及 revision、算法配置，并为各张量记录组件、原始参数名、所在文件、整数码和 scale 的键、原始形状、分组轴与 `block_shape`、存储 dtype。Q4_0 另记录高低半字节的次序，以便读出与写入前完全一致的整数码。下面是一条**示例权重**的记录，用小矩阵说明文件关系。示例按 K 方向每组的前半、后半配对打包。

```json
{
  "component": "transformer",
  "tensor": "example_proj.weight",
  "file": "transformer.safetensors",
  "weight_key": "example_proj.weight",
  "scale_key": "example_proj.weight_scale",
  "format": "Q4_0",
  "original_shape": [2, 256],
  "axes": ["out_features", "in_features"],
  "block_shape": [1, 128],
  "weight_dtype": "uint8",
  "scale_dtype": "float16",
  "packing": {"axis": "K", "low_nibble": "first_half", "high_nibble": "second_half"}
}
```

这条记录对应 512 个逻辑码、256 字节的打包码和 4 个 FP16 scale。加载器用原始模型配置装配组件，按清单逐张量读取整数码和 scale，反量化后装入模型。保留浮点的参数直接装入。每个固定权重在加载时反量化一次，后续去噪步复用它。

交付给部署同事的组合为选定的权重包、manifest、与其配套的激活配置和评测结果。`.safetensors` 是双方可检查的实验权重格式。端侧引擎的字节布局、转换方式和原生加载入口在部署规范明确后设计。

## Diffusers 推理与算子覆盖

`diffusers_runner.py` 沿用原 pipeline 的文本编码、调度、去噪和 VAE 解码流程。`qwen_image_21.py` 负责将配置中的组件和算子对应到实际模型。`hooks.py` 在选中的 `nn.Linear` 上注册 `forward_pre_hook`，把输入替换为当前策略重建的 FP16 激活，然后执行原来的 Linear。每次更换激活策略时移除旧 hook，避免同一输入被反复量化。

| 计算位置 | 接入方式与实验含义 |
| --- | --- |
| DiT 和文本编码器的 Linear 投影、MLP | Linear hook 覆盖实际调用该模块的输入。直接调用 `F.linear` 或融合执行的投影，在模型适配层按其真实执行路径处理。 |
| Attention 的 `Q @ K.T` | 默认关闭乘法入口处 Q、K 的激活 QDQ，直接使用当前 attention 路径中的浮点 Q、K。 |
| Attention 的 `P @ V` | 默认关闭乘法入口处 P、V 的激活 QDQ。Softmax 按 FP32 计算 P，随后按浮点基线的计算路径与 V 相乘。 |
| VAE 卷积 | VAE 含卷积以及以 `1×1 Conv2d` 实现的投影。实验若将某个卷积映射为矩阵乘，在实际卷积位置定义权重和激活的矩阵视图，再接入相同格式函数。按运行配置列出覆盖的卷积。 |
| Norm、Softmax 等非矩阵乘运算 | 显式保证以 FP32 计算，在矩阵乘边界转换 dtype。对 autocast 和融合 attention 核验实际执行精度，浮点对照采用同样的实现。 |

Diffusers 中 Qwen-Image-2.1 的投影和 attention 调用位于不同位置，VAE 也有独立的卷积路径。选择模块或插入局部适配时以实际执行代码为准。[DiT 实现](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_qwenimage21.py) · [VAE 实现](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoders/autoencoder_kl_qwenimage21.py)

在本框架中，矩阵乘使用重建后的浮点操作数，用于评估权重和激活离散化造成的生图质量变化。要进一步对齐 NPU 的整数累加、部分和缩放、溢出饱和与输出舍入，需要实际内核规范和对拍样例。时延、峰值内存及原生吞吐以端侧实测为准。

## 离线评测与实验规模

`generate.py` 为每个 prompt 和 seed 生成图片。浮点基线与所有候选复用同一初始 latent，并对齐分辨率、采样步数、sigma 序列、CFG、模型 revision 和计算后端。`evaluate.py` 使用 EvalScope 的 model-free 模式，通用指标走 `general_t2i`。输入是样本清单和磁盘上的图片，评分过程中无需运行 Qwen 图像生成 pipeline。[EvalScope 离线图片评测](https://evalscope.readthedocs.io/en/latest/user_guides/aigc/t2i.html#custom-evaluation)

每个样本保留 `id`、`prompt`、`seed` 和 `image_path`。配对评测再提供 `reference_image_path`，指向相同初始条件下的浮点基线图。以下清单中的相对路径由 `evaluate.py` 从项目根目录解析，随后将可访问的路径交给评分器。

```json
{"id": "sign_001_seed42", "prompt": "一张写着春日市集的海报", "seed": 42, "image_path": "outputs/runs/w4a8_20261211-10-15-22/images/sign_001_seed42.png", "reference_image_path": "outputs/runs/baseline_20261211-09-30-05/images/sign_001_seed42.png"}
```

| 要回答的问题 | 指标或基准 |
| --- | --- |
| 量化后与同条件的浮点图相差多少 | 配对 LPIPS 越低，图像在感知特征上越接近。需要像素级诊断时补充 SSIM、PSNR。 |
| 图片是否仍遵循提示词 | CLIPScore 越高，通常表示整体图文匹配越好。对象数量、颜色、位置等组合约束用 GenEval 分项，包含多项细节要求的长提示词可用 DPG-Bench。 |
| 图里的中英文是否还写得正确 | LongText-Bench 分别报告英文单词和中文字符匹配得分，固定转录评分器及版本。完全断网运行时，使用本地评分器和本地评分模型。 |
| 整体生成分布与真实数据有多接近 | 有匹配的真实参考集和足够样本时可补充 FID。小规模、同种子筛选以配对指标和任务得分为主。 |

离线评测保留各基准要求的元数据和官方打分口径。GenEval 可以在现成图片上调用官方评分器，DPG-Bench 和 LongText-Bench 可通过对应适配器接入。LongText-Bench 的 EvalScope 默认转录路径使用视觉服务，运行记录要注明实际使用的评分器。[GenEval](https://github.com/djghosh13/geneval) · [DPG-Bench](https://github.com/TencentQQGYLab/ELLA#-dpg-bench) · [LongText-Bench](https://evalscope.readthedocs.io/en/latest/benchmarks/longtext_bench.html) · [FID](https://arxiv.org/abs/1706.08500)

实验预算可以从下表起步。前两行是建议的工程预算，后两行给出采用完整基准协议时每个候选的图数。

| 阶段 | 每个候选的规模 | 用途 |
| --- | --- | --- |
| 快速筛选 | 32 个 prompt × 2 个 seed = 64 张 | 先比较浮点、W4A16、W4A8，查明显退化 |
| 候选比较 | 200 个 prompt × 2 个 seed = 400 张 | 分别改变组件、权重格式、激活块或算法，定位收益来源 |
| GenEval | 553 个 prompt × 4 张 = 2,212 张 | 测组合语义并查看分项退化 |
| LongText-Bench | 2 种语言 × 160 个 prompt × 4 张 = 1,280 张 | 测中英文长文本渲染 |

GenEval 和 LongText-Bench 按各自协议汇总所有采样结果。[GenEval 采样协议](https://papers.nips.cc/paper_files/paper/2023/file/a3bf71c7c63f0c3bcb7ff67c67b1e7b1-Paper-Datasets_and_Benchmarks.pdf#page=7) · [LongText-Bench 采样与评分说明](https://evalscope.readthedocs.io/en/latest/user_guides/aigc/t2i.html)

校准使用 `calibration.jsonl`，选策略使用 `eval_search.jsonl`。逐个组件开启权重量化可定位退化来源，随后尝试将敏感张量从 Q4_0 提升到 Q8_0，衡量增加存储带来的质量收益。固定同一份 Q4_0 权重比较 W4A16 与 W4A8，可估计激活离散化的影响。比较权重量化算法时固定分组、激活策略和样本。选定方案在独立的 `eval_holdout.jsonl` 上复测，报告相对浮点基线的指标变化、有效样本数、关键分项和退化明显的样图。可接受的下降阈值结合部署目标确定。

## 开源实现的参考范围

**LLMQuant。** 其 Q4_0、Q8_0 格式模块把整数码、scale 和一维 `group_size` 放在同一块结构中，格式的反量化函数可用于同格式的权重和激活。其 llama.cpp 模拟权重导出路径支持自定义分组，写入 safetensors 的是 QDQ 后的浮点权重，manifest 标为 `floating_weights_after_qdq`。本项目借鉴编解码、分组和数值对拍方法，并由自己的 writer 保存整数码和 scale。[LLMQuant Q8_0 实现](https://github.com/betacatZ/LLMQuant/blob/3598be83b49ca2e465c23519ae218b9f23c3de51/quantization/llamacpp_py/formats/q8_0.py) · [权重 QDQ](https://github.com/betacatZ/LLMQuant/blob/3598be83b49ca2e465c23519ae218b9f23c3de51/quantization/llamacpp_py/offline/weight_qdq.py) · [导出表示](https://github.com/betacatZ/LLMQuant/blob/3598be83b49ca2e465c23519ae218b9f23c3de51/quantization/llamacpp_py/offline/export_weights.py#L212)

LLMQuant 的 vLLM 插件在选定投影等位置对输入做激活 QDQ。其 Q8N0 路径实现二维 `(m, k)` 共享 scale，支持 M 尾块，并有自己的 FP32 scale 和舍入规则。插件保留原生 attention，内部的 `Q @ K.T`、`P @ V` 均未插入激活 QDQ。对本项目有用的是接入思路和可对照的测试，Diffusers 侧使用上文的 Q4_0、Q8_0 函数及模型适配层。[LLMQuant 二维激活实现](https://github.com/betacatZ/LLMQuant/blob/3598be83b49ca2e465c23519ae218b9f23c3de51/quantization/llamacpp_py/formats/q8n0.py#L69) · [vLLM 插件](https://github.com/betacatZ/LLMQuant/blob/3598be83b49ca2e465c23519ae218b9f23c3de51/quantization/llamacpp_py/runtime/vllm/plugin.py#L206)

**Unsloth 和 GGUF。** Unsloth 的 Turbo 发布采用 Dynamic 2.0，按张量敏感度给重要层保留更高精度。这批 GGUF 存的是 DiT，运行时另配文本编码器和 VAE，支持 Unsloth Desktop、ComfyUI-GGUF、stable-diffusion.cpp。其逐张量筛选方法可以参考，Q4_K_S、Q4_K_M 等混合配方可作为外部比较对象。本框架从原始 Turbo 浮点权重搜索仅用 Q4_0、Q8_0 的自定义方案。[Unsloth Turbo 模型卡](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/blob/main/README.md)

## 实现验收

- **数值和文件往返。** 对同一份整数码和实际保存的 scale，内存中直接反量化得到的 FP16 张量，应与写入 safetensors 再读回的结果逐元素相同。用已知输入覆盖 Q4 半字节顺序、Q8 的半整数舍入、二维尾块及全零块。
- **参考实现的差异。** 如果在相同输入、分块和精度下发现会改变整数码、scale 或重建值的实现错误，及时报告最小复现、预期值、实际值和影响范围，说明差异发生在参考实现还是本项目的适配步骤。
- **算子覆盖和精度。** 核对实际生图中接受激活 QDQ 的目标层及 Norm、Softmax 的计算 dtype。默认配置下，`Q @ K.T` 和 `P @ V` 两处乘法入口的激活 QDQ 次数均为零。每次加载只重建一次权重，每次选中算子调用只执行一次对应的激活模拟。
- **质量与端侧对齐。** 用留出集指标和样图选出交付配置。与部署同事共同确认 NPU 支持的分块、K 方向对齐、scale 精度、打包顺序和累加舍入，再用同一批张量检查端侧结果。
