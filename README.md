# DiffusionQuant

用 Qwen-Image-2.1-Turbo 生成浮点对照图和量化实验图，再对已保存的图离线评分。运行 [浮点脚本](scripts/run_baseline.sh) 和 [量化脚本](scripts/run_quant.sh) 可在相同样本和噪声下比较文本编码器、DiT 的 Linear 权重与激活量化，以及 [VAE 卷积的权重与激活量化](README_INFER.md#vae-卷积量化)。

- [服务器单图推理](README_INFER.md#服务器单图推理) 用 `python example.py` 从一条提示词生成一张图，无需准备评测集。
- [推理说明](README_INFER.md) 包含本地数据布局、子集配额、推理参数和输出目录。
- [离线评测说明](README_EVAL.md) 包含评分模型的本地路径、裁判服务、配对 LPIPS、CLIP 和评分结果。
