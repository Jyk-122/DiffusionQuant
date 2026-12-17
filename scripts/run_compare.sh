#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

args=(
  # 第一个目录是 baseline，后续目录依次与它比较。
  "outputs/runs/baseline_20261214-02-16-38"
  # "outputs/runs/w4a8_YYYYMMDD-HH-MM-SS"
  # "outputs/runs/w8a8_YYYYMMDD-HH-MM-SS"

  # 默认显示全部基准。只看一项时取消下一行注释，可选 dpg_bench、longtext_bench、gedit、qwen_image_bench。
  # --bench dpg_bench

  # 取消注释导出 Excel，劣于 baseline 的分数标红加粗。需要安装 openpyxl。
  # --output "outputs/compare.xlsx"
)

"${PYTHON:-python3}" compare.py "${args[@]}" "$@"
