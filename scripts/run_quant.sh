#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# 模型、数据、设备、分辨率、步数和种子沿用 run_baseline.sh，命令行可覆盖任意参数。
# scripts/run_quant.sh --components dit --bench dpg_bench
# scripts/run_quant.sh --components text_encoder --text-encoder-activation-format fp16
# scripts/run_quant.sh --components dit --dit-weight-format fp16    # 仅 A8
# scripts/run_quant.sh --components dit --dit-weight-format fp16 --dit-weight-path /path/transformer.safetensors
args=(
  --mode quant
  --run-dir outputs/runs/quant            # 输出目录前缀，可改成实验名
  --components text_encoder dit           # 只启用列出的组件。可选 text_encoder、dit 或两者

  # Qwen3-VL 语言层 Linear。权重可选 fp16 / q4_0 / q8_0，激活可选 fp16 / q8_0。
  --text-encoder-weight-format q8_0
  --text-encoder-group-size 128
  --text-encoder-activation-format q8_0
  --text-encoder-activation-block-shape 1 128

  # DiT transformer_blocks 内的 Linear。读取权重文件时关闭这组在线权重 QDQ。
  --dit-weight-format q4_0
  --dit-group-size 128
  --dit-activation-format q8_0
  --dit-activation-block-shape 64 128
)

exec bash scripts/run_baseline.sh "${args[@]}" "$@"
