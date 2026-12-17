#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

args=(
  # 每行一个运行目录，按从左到右的列顺序填写。也可以指定 metrics 下的某次评分目录。
  "outputs/runs/baseline_20261214-02-16-38"
  # "outputs/runs/w4a8_YYYYMMDD-HH-MM-SS"
  # "outputs/runs/w8a8_YYYYMMDD-HH-MM-SS"

  # 默认显示全部基准。只看一项时取消下一行注释，可选 dpg_bench、longtext_bench、gedit、qwen_image_bench。
  # --bench dpg_bench
)

"${PYTHON:-python3}" compare.py "${args[@]}" "$@"
