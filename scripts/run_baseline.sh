#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# 在这里改成本机路径。run_quant.sh 也使用以下推理设置，相对路径从项目根目录算起。
args=(
  --model "/data3/jiangyikun/AIGC/models/Qwen-Image-2.1-Turbo"
  --data-dir "datasets"
  --subsets "configs/subsets.json"     # 每个子集各抽多少条
  --shared-dir "outputs/shared"        # 浮点与量化运行共用的噪声和编辑原图
  --run-dir "outputs/runs/baseline"    # 目录前缀，推理时自动加时间戳

  --device cuda                       # 例如 CUDA_VISIBLE_DEVICES=1 scripts/run_baseline.sh
  --dtype float16                     # float16 或 bfloat16
  --resolution 1024
  --num-inference-steps 8             # 测 4 步时改成 4
  --sample-seed 42                    # 子集内抽样的种子
  --seeds 42                          # 每条样本的生图种子，可写多个，如 42 43

  # 默认按配额文件运行。只跑指定基准时，取消下一行注释并保留需要的名字。
  # --bench dpg_bench longtext_bench gedit qwen_image_bench
)

exec "${PYTHON:-python3}" generate.py "${args[@]}" "$@"
