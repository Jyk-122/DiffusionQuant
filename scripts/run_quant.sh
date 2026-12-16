#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# 采样设置沿用 run_baseline.sh。量化策略统一在 YAML 中修改。
# scripts/run_quant.sh --bench dpg_bench
# scripts/run_quant.sh --quant-config configs/my_experiment.yaml
exec bash scripts/run_baseline.sh \
  --mode quant \
  --run-dir outputs/runs/quant \
  --quant-config configs/qwen_image_2_1_turbo.example.yaml "$@"
