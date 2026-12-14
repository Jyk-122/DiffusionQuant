# DiffusionQuant 量化实验框架设计

DiffusionQuant 面向 Qwen-Image-2.1-Turbo 的 NPU 端侧部署。实验在端侧允许的格式和分组下，为每个权重张量选择 Q4_0 或 Q8_0，并分别衡量权重量化算法和运行时激活量化对生图质量的影响。最终交给部署同事的是通过质量评测的整数权重、解释权重布局的清单，以及配套的激活配置。

## 实现顺序

**第一阶段验证 Q4_0、Q8_0 格式，同时模拟权重量化和激活量化。** 两条路径独立开关，都通过量化再反量化（QDQ）得到 FP16 张量，交给原浮点算子计算。选中的权重只重建一次。启用 A8 时，选中的 Linear 每次前向都对当次输入执行 Q8_0 QDQ。

| 阶段 | 改动 | 要回答的问题 |
| --- | --- | --- |
| 1. 格式与 QDQ | 两个格式各提供 `quantize` 和 `dequantize`。用 LLMQuant 对拍后，在 Mac 做单图对照，在 GPU 服务器评测文本编码器和 DiT 的不同组合 | 整数码、scale、重建值和分组是否正确？权重和激活分别带来多少误差？ |
| 后续算法与交付 | 优化整数码和量化参数，按组件导出、加载，在 GPU 服务器上评测组合 | 哪些组件、张量和精度组合值得部署？ |

第一阶段支持在线权重 QDQ、读取已有的未打包逻辑码和动态激活 QDQ。优化算法、量化权重导出、`pack` 和 `unpack` 留到后续实现。正式推理入口为 `generate.py`，离线评测使用 `evaluate.py`。需要生成可复用权重包时再增加 `quantize.py`。

### 第一阶段的本地对照

`tests/run_mac.sh` 每次只推理一张图。`--mode baseline` 使用原始浮点权重，关闭权重和激活 QDQ。`--mode quant` 只运行脚本指定的量化配置，可以在没有基线图时独立执行。测试脚本和临时重建权重只在本地维护，LLMQuant 仅用于核对格式数值。

`--components text_encoder` 和 `--components dit` 分别单测文本编码器和 DiT，`--components text_encoder dit` 同时量化两者。未选中的组件保持浮点。两组参数分别使用 `--text-encoder-` 和 `--dit-` 前缀，各自设置权重格式、权重 group size、激活格式和激活分块。将任一格式设为 `fp16` 即可关闭该项 QDQ。

纯文生图只量化 Qwen3-VL 的 `model.language_model.layers.*` 内的 Linear，保留 Embedding、Norm、视觉分支和 `lm_head` 的原有精度。文本只编码一次，按层取用权重时执行 QDQ。DiT 只量化 `transformer_blocks.*` 内的 Linear，重建的权重通过临时文件在各去噪步间复用。

两种模式共用 `--run-dir` 下的 `noise/`。首次用独立的 CPU 生成器按 seed 创建 FP32 初始噪声，后续按 seed、分辨率、通道数和 VAE 缩放倍数读取同一份张量。每次独立编码提示词，保存输入张量和生效配置。复用历史浮点图时核对提示词、采样设置、实际噪声和文本掩码。只量化 DiT 时还要求文本特征完全相同。启用文本量化时允许同形状的特征值变化，并在 `settings.json` 中记录相对浮点基线的文本特征 L2 误差。找到匹配基线即可生成 `comparison.png`，无需再次推理基线。

| 对照组合 | 固定条件 | 观察目标 |
| --- | --- | --- |
| FP16 与 W4A16 或 W8A16 | 激活保持 FP16 | 单独观察 Q4_0 或 Q8_0 权重误差 |
| FP16 与 W16A8 | 使用同一份 FP16 权重 | 单独观察 Q8_0 激活误差 |
| W4A16 与 W4A8 | 各次从相同原始权重按相同 Q4_0 分块重建 | 观察开启 A8 后的额外变化 |

## 模型范围与浮点基线

模型由 `text_encoder`（Qwen3-VL）、`transformer`（DiT）、`vae` 三个可独立替换的组件组成。固定基础模型版本、processor、scheduler、提示词、初始噪声、分辨率和实际 sigma 序列。默认使用 checkpoint 自带的 8 个去噪步和 CFG 1。步数在运行脚本的 `--num-inference-steps` 设置，运行记录保存生效的 sigma 序列。[Qwen Turbo 模型卡](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) · [pipeline 组件与采样配置](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/model_index.json)

浮点对照关闭全部量化。两条路径采用相同的矩阵乘精度、Norm 精度、attention 后端与 KV 缓存策略。目标是矩阵乘输入 FP16，Norm 和 Softmax 使用 FP32，并核验后端的实际行为。官方 BF16 默认管线的结果可单列，避免把浮点精度变化归因于量化。

## 工程目录与职责

Mac 单图与服务器共用量化参数、目标层筛选、权重分批重建和激活 hook。Mac 使用逐层卸载，服务器将重建权重直接写回已加载的组件。

| 位置 | 职责 |
| --- | --- |
| `src/formats/q4_0.py`、`src/formats/q8_0.py` | 对逻辑矩阵做参考量化和反量化，共用同一套权重与激活数值规则。Q4 的字节打包与解包在需要导出时补充 |
| `src/algorithms/` | 实现权重量化算法并导出组件。基础算法直接调用格式层，高级算法按自己的目标优化码和 scale，共用一个导出实现 |
| `src/inference/diffusers_runner.py` | 装配并执行 Diffusers 管线，分别在模型加载和生图时调用下面两个模块 |
| `src/inference/quant_config.py` | 解析两组量化参数，将命令行的 `dit` 映射到 `transformer`，筛选 Linear 并核对分块宽度 |
| `src/inference/quant_weight.py` | 对原始权重分批做 QDQ，或按组件路径读取清单与逻辑码、反量化并写回对应组件 |
| `src/inference/quant_activation.py` | 按组件和算子选择激活量化位置，处理输入形状与动态 QDQ，统一注册和移除 hook |
| `src/evaluation/` | 在服务器上对已生成的图像做离线评测 |

`src/utils.py` 集中管理生成与评分共用的摘要计算、JSON 读写和原子文件写入。

## 编码规范

- 按接口约定直接写正常的计算流程。变量和函数名要能说明用途，尽量减少嵌套，让读者能顺着代码看懂数据如何变化。
- 工程代码避免防御式编程，少写重复判空、形状检查和 `assert`。边界用例、整数码范围和反量化结果等校验放在测试文件中。
- 异常默认向上抛出，只有当前层有明确的处理办法时才写 `try/except`。
- 用简短的中文注释解释不容易从代码看出的约定，例如哪些元素共享一个 scale，或 Q4_0 的高低半字节分别对应哪些元素。

## 权重与激活共用的量化接口

### 两个函数的约定

`q4_0.py` 和 `q8_0.py` 统一接收逻辑张量 `[..., M, K]`，只对最后两维分块。每组前导下标对应一个独立矩阵，分别计算 scale。Linear 权重 `[Cout, Cin]` 和激活 `[B, T, Cin]` 可直接传入。卷积由调用方确定量化位置和元素排列，转换到逻辑形状后再调用格式层。

| 接口 | 输入与返回值 |
| --- | --- |
| `quantize(x, block_shape) → (codes, scales)` | 输入 FP16、BF16 或 FP32。输出与 `x` 形状、元素顺序相同的逻辑整数码，以及每块一个 FP16 scale |
| `dequantize(codes, scales, block_shape) → x_hat` | 按相同分块解释整数码与**实际存储的 scale**，在 FP32 中重建，返回与整数码同形状的 FP16 张量 |

`block_shape=(m, k)` 表示相邻 `m` 行、`k` 列共享一个 scale。单行分组 `group_size=g` 等价于 `block_shape=(1, g)`。建议将一维参数在入口处转成二维形式，后续只传、只记录一个 `block_shape`，避免两处设置互相覆盖。分组大小由调用方指定，32 是参考规格。

| 使用场景 | 何时调用 `quantize` | 何时调用 `dequantize` |
| --- | --- | --- |
| 本地权重 QDQ | 每份原始权重处理一次 | 紧接着重建 FP16 权重，去噪各步复用 |
| 基础权重算法与导出 | 离线生成整数码和 scale | 加载该组件时重建一次 |
| 优化后的权重 | 算法可以自行搜索整数码和 scale | 加载时直接解释搜索结果，避免重新量化 |
| 激活 QDQ | 每次调用选中算子时，依据当次输入计算 | 在同一次前向中立即重建，传给原算子 |

以 W4A8 为例，权重分块可取 `(1, 32)`，激活分块可独立取 `(64, 128)`。固定权重用 Q4_0 重建为 `W_hat`。对于第 t 步实际传给 Linear 的输入 `X_t`，`q8_0.quantize` 计算当次的整数码和各块 scale，`q8_0.dequantize` 立即重建 `X_hat_t`，随后计算 `X_hat_t @ W_hat.T + b`。同一层下次调用时重新计算激活 scale，权重继续复用。

### 二维分块

以输入 `X[T, K]` 和权重 `W[O, K]` 的 Linear 为例，浮点计算为 `X @ W.T + b`。量化权重时 `M=O` 表示输出通道数，量化输入时 `M=T` 表示 token 数。两者可以使用不同的块形状。`(1, K)` 是逐行，`(M, 1)` 是逐列，`(M, K)` 是整张矩阵共享一个 scale。

当 `K` 可被 `k` 整除时，`scales` 的形状为 `[..., ceil(M/m), K/k]`。`x[..., i, j]` 使用对应的 `scales[..., i // m, j // k]`。分批处理大权重时按完整行块切分，只有整个矩阵的最后一批可以包含 M 尾块。

M 方向的最后一块不足 `m` 行时，在每个矩阵末尾独立补零，一次计算所有块的峰值。补零不会改变 Q8_0 的绝对值最大值，也不会改变 Q4_0 按行优先顺序选中的首个带符号峰值。编码和反量化都直接处理原始的 `[..., M, K]` 张量。

| 逻辑张量 | `block_shape` | `scales` 形状 | 含义 |
| --- | --- | --- | --- |
| DiT 投影权重 `[4096, 4096]` | `(1, 32)` | `[4096, 128]` | 每个输出通道分 128 组 |
| 激活 `[150, 256]` | `(1, 128)` | `[150, 2]` | 每个 token 两组 |
| 同一激活 `[150, 256]` | `(64, 128)` | `[3, 2]` | 依次覆盖 64、64、22 个 token，最后 22 行也有两个独立的 scale |
| 批量激活 `[2, 150, 256]` | `(64, 128)` | `[2, 3, 2]` | 两个样本各有 6 个 scale，尾块不跨样本 |

**K 方向尾块待讨论。** `K % k ≠ 0` 时如何做数值分组、Q4 半字节打包和端侧对齐是三个问题。本轮只明确上表所覆盖的情形，保留 VAE 的非整除实例供后续讨论。

对于 `[B, T, K]` 激活，Linear 输入 hook 对整批张量调用一次 `quantize` 和一次 `dequantize`。二维输入默认按 `[M, K]` 处理。若第一维表示独立样本，调用方应先将 `[B, K]` 转为 `[B, 1, K]`。单次调用里已经拼接的文本和图像 token 可按实际顺序跨模态分组，分开调用的投影各自统计。跨模态共享 scale 是待验证的实验假设。

### 数值规则

对照 [LLMQuant Q4_0](https://github.com/betacatZ/LLMQuant/blob/e008d3556a12f0eca94b559a0b5dba7db4a41ef4/quantization/llamacpp_py/formats/q4_0.py)、[LLMQuant Q8_0](https://github.com/betacatZ/LLMQuant/blob/e008d3556a12f0eca94b559a0b5dba7db4a41ef4/quantization/llamacpp_py/formats/q8_0.py) 和 [GGML 参考实现](https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c)。每块在 FP32 中计算 `d` 和 `inv = 1/d`。当 `d = 0` 时取 `inv = 0`。用这个 FP32 倒数编码，同时将 `d` 转成 FP16 保存为 `s`。解码时将 `s` 转回 FP32 参与乘法，结果最后转为 FP16。

| 格式 | 参考编码 | 逻辑码 | FP32 重建 |
| --- | --- | --- | --- |
| Q4_0 | 按块内先行后列的顺序，取首个绝对值最大的带符号元素 `peak`。`d = peak / -8`，`u = min(15, trunc(x × inv + 8.5))` | `uint8`，范围 `[0, 15]` | `(float(u) - 8) × float(s)` |
| Q8_0 | `d = absmax / 127`，对 `x × inv` 就近舍入，恰在半整数处远离零 | `int8`，参考范围 `[-127, 127]` | `float(q) × float(s)` |

Q4_0 的 scale 可为负。码 `8` 代表数值零，解码应先转成有符号或浮点类型再减 8，避免无符号下溢。Q8_0 以码 `0` 表示零。两者都无需为每块估计或保存独立的 zero point。今后引入非对称格式时，再由新格式定义 zero point 的形状、类型及解码公式。

第一阶段直接使用逻辑码做 QDQ。LLMQuant 的 Q4_0 返回打包码，参考对拍时先将它解开。将来导出时由 `q4_0.py` 提供 `pack` 和 `unpack`。以 `(1, 32)` 为例，每组前 16 个码放低半字节，后 16 个码放对应的高半字节。GGML 标准块宽为 32，其他分块复用其数值规则，需单独说明存储布局。[GGML 块结构](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h)

Q8_0 存在一个已复现的 FP16 边界。对 `[65504, 0, …, 0]`，存储的 scale 为 `516`，首个码为 `127`，FP32 重建为 `65532`，再用 PyTorch 转为 FP16 得到 `inf`。保留这个对拍样例，端侧是否饱和到有限值待核实。

## 权重量化算法与组件导出

### 算法的职责

`src/algorithms/` 负责从原始浮点组件得到最终整数码和量化参数，并能导出该组件。基础算法直接调用 `formats` 的 `quantize`。需要校准的算法自行决定采集哪些输入、输出、去噪时间步，以及如何优化裁剪、舍入或 scale。以 Linear 为例，一个可选目标是最小化校准输入上 `X @ W.T` 与 `X @ W_hat.T` 的均方误差。评估候选时用格式层的 `dequantize` 从候选码和存储精度的 scale 重建 `W_hat`。[AutoRound](https://github.com/intel/auto-round) · [DeepCompressor](https://github.com/nunchux-ai/deepcompressor)

离线配置选择目标组件、算法、默认格式和分块，并允许逐张量覆盖。算法将**最终选中的整数码和 scale** 直接交给共用的导出逻辑。先重建再交给参考量化器可能改变优化后的结果。更换权重算法或分块时从原始权重开始。对需要额外变换的算法，组件包还须包含复现其结果所需的变换信息。

### 三个组件独立量化、保存和加载

每次可只量化一个组件。当前可加载只含选中张量逻辑码和 scale 的文件，其余参数沿用原始 Diffusers 模型。如果文件还包含浮点保留项，需要给全该组件剩余的状态字典条目。正式导出时每种候选保存一份完整的组件权重。一次推理为每个要替换的组件指定一个文件路径。

例如三个组件各有 FP、Q4、Q8 三个候选时，浮点版本来自原始模型。只需额外导出 `3 × 2 = 6` 份组件包，即可按需装配 `3³ = 27` 种组合（含全浮点）。这节省了存储和重复量化，组合质量仍需实测。若一个算法联合调整了多个组件或依赖特定上游的校准分布，应记录这些依赖，并验证交叉组合的适用性。

建议每个候选单独使用一个目录，保留现有的 safetensors 与 JSON 清单分工。下面只列出两个候选。

```text
outputs/weights/
├── transformer/q4_g32/
│   ├── transformer.safetensors
│   └── quantization_manifest.json
└── text_encoder/q8_g128/
    ├── text_encoder.safetensors
    └── quantization_manifest.json
```

加载器从传入文件的同目录读取 `quantization_manifest.json`。当前清单用 `component` 指明管线组件名，用 `tensors` 列出量化项。每条记录的 `tensor` 是组件内的权重名，`weight_key` 与 `scale_key` 是 safetensors 文件内的键。下面以 DiT 的一层为例。[Safetensors PyTorch 接口](https://huggingface.co/docs/safetensors/api/torch)

```json
{
  "component": "transformer",
  "tensors": [
    {
      "tensor": "transformer_blocks.0.attn.to_q.weight",
      "weight_key": "transformer_blocks.0.attn.to_q.codes",
      "scale_key": "transformer_blocks.0.attn.to_q.scales",
      "format": "Q4_0",
      "block_shape": [1, 128]
    }
  ]
}
```

逻辑码形状和层权重一致，Q4_0 使用 `uint8`，Q8_0 使用 `int8`。上述投影的形状为 `[4096, 4096]`，按 `(1, 128)` 分块得到 `[4096, 32]` 的 FP16 scale。当前不支持打包数据，`packing` 省略或取 `"none"`。后续交付用清单再补充版本、基础模型指纹、算法与校准依赖、打包布局等信息。

## 推理参数与前向准备

`scripts/run_quant.sh` 复用 `scripts/run_baseline.sh` 的采样参数。两个组件分别配置权重格式、group size、激活格式和激活分块。每个组件可沿用浮点权重、执行在线权重 QDQ 或读取量化文件，激活独立配置。读取文件时权重位宽和分块由组件清单决定。具体命令见[推理说明](README_INFER.md#运行量化实验)。

下面是 `args.quantization` 中的一组生效配置，同时展示文本权重 QDQ、读取 DiT 权重文件和 DiT 激活量化。

```yaml
weights:
  text_encoder:
    module_pattern: "model.language_model.layers.*"
    module_type: Linear
    format: Q8_0
    block_shape: [1, 128]
weight_paths:
  transformer: outputs/weights/transformer/q4_g32/transformer.safetensors
activation:
  transformer:
    module_pattern: "transformer_blocks.*"
    module_type: Linear
    format: Q8_0
    block_shape: [64, 128]
```

目前只开放 `text_encoder` 和 `transformer`。三个映射同时为空即为浮点基线。保留同一组采样设置和共享噪声，每次只运行当前配置。

### runner 的调用点

| 调用位置 | runner 中的一行调用 | 入口所在模块 |
| --- | --- | --- |
| `load_pipeline(args)` 装配组件时 | `load_quantized_weights(pipe, quant["weight_paths"])` | `quant_weight.py` |
| `load_pipeline(args)` 移到目标设备后 | `apply_weight_qdq(pipe, quant["weights"])` | `quant_weight.py` |
| `generate` 的样本循环外 | `with use_activation_qdq(pipe, activation) as calls:` | `quant_activation.py` |

**权重加载。** `load_quantized_weights` 核对组件、目标 Linear、形状、整数码和 scale 后，调用对应格式的 `dequantize` 写回浮点参数。`apply_weight_qdq` 按完整行块分批量化和反量化，避免整层同时保留大量 FP32 临时张量。两条路径都保留原参数对象、运行精度和设备，后续样本和去噪步复用重建结果。

**激活模拟。** `use_activation_qdq` 在进入上下文时按配置给选中的 Linear 注册 `forward_pre_hook`。每次前向用当次输入做 QDQ，恢复原形状后传给原算子。未配置激活量化时直接执行原流程。正常结束或异常退出时都移除 hook，避免影响下一组对照。本地 `tests/test_mac.py` 在文本编码和 DiT 去噪阶段分别调用该入口，仅为当前组件安装 hook。直接调用 `F.linear` 或融合算子的路径需单独核对。

`inference_config.json` 记录实际组件文件、对应指纹、激活分块、目标与实际命中的算子。`sampling_id` 仍标识两条路径共用的采样条件，量化策略另记，避免配对评测因策略不同而拒绝同一组样本。

`W4A8` 中的 A8 只覆盖选定算子的输入。选中 Q/K/V 投影时处理进入各投影的激活，默认保持 attention 内部 `Q @ K.T` 和 `P @ V` 的浮点计算。需要定位误差开始放大的时间步时，可记录选定步的预测或 latent，比较相对误差和余弦相似度。对照实验使用重建后的浮点操作数评估数值误差，整数内核的时延、内存和吞吐由端侧实测。

## 三个组件如何隔离验证

| 改动对象 | 固定或复用 | 需要重新计算 |
| --- | --- | --- |
| `text_encoder` | 同一提示词、processor、原图（编辑时）、初始噪声、DiT 与 VAE | 两条路径各自编码条件，再分别去噪。共用浮点文本特征会绕过被测组件 |
| `transformer` | 文本编码器不变时可复用条件特征，固定初始噪声和 VAE | 两条路径各自完成全部去噪步，每次生成独立建立 DiT 的 KV 缓存 |
| `vae` 解码 | 可固定同一个去噪结束的 latent，隔离解码误差 | 分别执行 `post_quant_conv` 和 `decoder` |
| `vae` 编码 | 用同一张编辑输入图、同一预处理和初始噪声 | 分别执行 `encoder` 和 `quant_conv`，再用各自的条件 latent 跑后续流程 |

纯文生图时，Qwen3-VL 只编码文本，VAE 只负责解码。图像编辑时，同一张原图会分别送入 Qwen3-VL 和 VAE。[Qwen-Image-2.1 管线](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py)

- Qwen3-VL 将视觉特征和编辑指令一起编码，最后一层的隐藏状态经整理得到 `prompt_embeds`，传给 DiT 的 `encoder_hidden_states`。
- VAE 编码原图得到条件 latent，沿序列维与当前待去噪的目标 latent 拼接，传给 DiT 的 `hidden_states`。每步只更新目标 latent。

DiT 组装联合序列时，保留已融合原图信息的文本位置，将原图的每个视觉占位展开为 4 个位置，填入经投影的 VAE latent。因此单测语言层量化时，应固定原图的 VAE latent 和初始噪声，分别计算浮点与量化的图文条件。[DiT 实现](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/models/transformers/transformer_qwenimage21.py)

当前暂不量化卷积。Qwen3-VL 视觉分支的 `model.visual.patch_embed.proj` 是 `Conv3d`，本地权重形状为 `[1152, 3, 2, 16, 16]`。当前文本量化范围仅包含语言层的 Linear，视觉分支整体保持浮点。下文的 VAE 卷积方案留待确认 NPU 算子布局后再选定。[Qwen3-VL 实现](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)

## VAE 卷积如何复用量化格式

### 权重可以按矩阵分块

一个输出通道对应一个滤波器。对于 `groups=1` 的卷积，每个输出位置都用同一组滤波器对局部输入做点积。按 PyTorch 权重顺序将 `[Cout, Cin, Kh, Kw]` 展开为 `[Cout, Cin × Kh × Kw]`，就能复用 Linear 权重的二维分块与 QDQ。重建后恢复卷积核原形状，保留原算子的 bias、步幅和填充逻辑。只做权重 QDQ 时完全可以继续调用原卷积，无需展开整幅输入图。[PyTorch Conv2d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html)

以本地 Qwen-Image-2.1-Turbo 的 VAE 权重为例，下面的 K 顺序依次是输入通道、核行、核列，核列变化最快。

| VAE 参数 | 权重形状 | 展开后的 `[M, K]` | 单行每 32 个权重分组 |
| --- | --- | --- | --- |
| `decoder.mid_block.attentions.0.to_qkv.weight` | `[3456, 1152, 1, 1]` | `[3456, 1152]` | 每行 36 组 |
| `decoder.conv_in.weight` | `[1152, 64, 3, 3]` | `[1152, 576]` | 每行 18 组 |
| `decoder.conv_out.weight` | `[4, 144, 3, 3]` | `[4, 1296]` | 每行 40 个完整组，余 16 个元素 |
| `encoder.conv_in.weight` | `[96, 4, 3, 3]` | `[96, 36]` | 每行 1 个完整组，余 4 个元素 |

本地 VAE 文件有 88 个四维卷积权重，按上面的矩阵视图有 7 个张量的 K 不能被 32 整除。这是文件中的张量数，实际覆盖以本次前向为准。Diffusers 0.43.0 中的 `QwenImage21CausalConv3d` 继承 `nn.Conv2d`，单帧路径先去掉时间维并显式填充，再调用二维卷积。仅筛选 `nn.Linear` 会遗漏 VAE 内用 `1×1 Conv2d` 实现的 QKV 和输出投影。[Qwen-Image-2.1 VAE 实现](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/models/autoencoders/autoencoder_kl_qwenimage21.py)

归约轴 K 的顺序会改变分到同一块里的元素。若 NPU 按核位置优先、通道连续的顺序计算，需按实际顺序重排并记录布局。对于 `groups > 1`，应按各卷积组理解连接，单组的 K 为 `(Cin / groups) × Kh × Kw`。卷积的 `groups` 与量化的 `group_size` 含义不同。

### 激活需要先确定量化位置

`1×1`、步幅 1、无填充的普通卷积等价于每个空间位置共用一个 Linear。对 `3×3` 卷积则要区分以下两种实验。

| 位置 | 每张图的逻辑矩阵 | 数值含义 |
| --- | --- | --- |
| 卷积输入特征图 | 将通道移到最后，得到 `[H × W, Cin]` | 每个位置的值量化一次，重叠窗口复用同一个重建值，可在原卷积入口做 QDQ |
| 卷积展开后的局部窗口 | 按实际填充、步幅及膨胀率抽取窗口，得到 `[Hout × Wout, Cin × Kh × Kw]` | 同一像素可出现在多个窗口，所处分块和 scale 可能不同，重建值也可能不同 |

后者需要在展开后的矩阵乘入口模拟。普通的卷积输入 hook 无法表达同一像素在不同窗口里的多个重建值。可用小张量的 `Unfold` 加矩阵乘做数值对照，并检查显式 padding 只应用一次。[PyTorch Unfold](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Unfold.html)

**待讨论。** VAE 的激活量化位置、核内 K 排列和 K 尾块处理留待端侧规范与实验需求明确。建议先以 `1×1` 投影验证和 Linear 的一致性，再用 `3×3` 验证权重 QDQ 和两种激活视图的差异。

## 离线评测与实验规模

`generate.py` 为每个 prompt 和 seed 生成图片。浮点基线与所有候选复用同一初始 latent，并对齐分辨率、采样步数、sigma 序列、CFG、模型 revision 和计算后端。`evaluate.py` 使用 EvalScope 的 model-free 模式，通用指标走 `general_t2i`。输入是样本清单和磁盘上的图片，评分过程中无需运行 Qwen 图像生成 pipeline。[EvalScope 离线图片评测](https://evalscope.readthedocs.io/en/latest/user_guides/aigc/t2i.html#custom-evaluation)

配对评测分别读取候选与浮点基线目录的 `samples.jsonl`，相对图片路径从各自的运行目录解析。`evaluate.py` 按样本 ID 配对并核对提示词、seed、尺寸、`sampling_id` 和初始噪声哈希等条件。编辑任务还要核对原图哈希。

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

### 第一阶段检查格式、权重 QDQ 和激活 QDQ

| 检查项 | 对照方法与预期结果 |
| --- | --- |
| 单行分组 | 用相同输入对拍 LLMQuant `e008d35` 的 `group_size=32、64、128`。解开 Q4 参考码后逐元素比较逻辑码，按位比较 FP16 scale，再将参考重建值转成 FP16 比较 |
| 二维分块 | 用独立的逐块计算核对结果。例如将 `[150, 256]` 按 `(64, 128)` 切成 6 块，各自按行顺序展平，只对块内真实元素计算。核对所有码、6 个 scale 和元素恢复顺序 |
| 批量分块 | 对含多个前导维度的张量一次量化，和逐矩阵处理的整数码、FP16 scale、重建值逐位比较。覆盖非连续输入及 M 尾块 |
| 零值与极值 | 全零块的 Q4 码为 8，Q8 码为 0，均重建为零。Q4 同块依次放 `+8、-8`，其余为零，预期 `d=-1`，前两码为 `0、15`，重建为 `+8、-7`。交换两项应改变 scale 符号 |
| 舍入与精度 | Q8 同块放 `127、0.5、-0.5`，其余为零，预期前三码为 `127、1、-1`。另选 FP16 无法精确存储的 scale，核对编码用 FP32 倒数、重建用已存 scale，并覆盖前述溢出样例 |
| 权重 QDQ | 核对分批与整层重建一致，每份权重只处理一次。相同 Q4 配置可与现有 LLMQuant 对照 |
| 激活 QDQ | 用幅值不同的两份输入连续调用同一个 Linear，逐次与手动 Q8_0 QDQ 后的 Linear 输出比较。核对每次重新计算 scale、只执行一次输入 QDQ、移除 hook 后恢复浮点路径。默认 `Q @ K.T` 和 `P @ V` 的输入 QDQ 次数均为零 |
| 本地生图 | 按上文的对照组合固定 prompt、seed、初始噪声和采样设置。仅在文本编码器保持浮点时固定文本特征。按组件记录权重与激活格式、各自的分块和命中的层。图片用于观察误差，格式正确性以张量对拍为准 |

若发现与参考实现存在影响数值的差异，保留最小输入、预期值、实际值与影响范围，定位到分块、编码、scale 存储或反量化中的具体步骤。

### 后续阶段按功能验收

- **组件加载。** 对同一份最终整数码和 scale，内存重建与导出后重载的 FP16 张量逐元素相同。检查 Q4 半字节顺序、浮点保留项、独立替换和不兼容包的报错。
- **端侧对齐。** 与部署方确认分块、K 轴顺序和对齐、scale 精度、打包和累加舍入。用同一批张量对拍，再用留出集和样图评估交付组合。
