#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
# export TORCH_HOME="/data/torch"     # LPIPS 权重放在该目录的 hub/checkpoints/ 下

args=(
  --run-dir "outputs/runs/baseline_YYYYMMDD-HH-MM-SS"    # 换成推理实际打印的目录
  # 做配对评测时，上一行填量化运行目录，下一行填对应的浮点运行目录。
  # --reference-dir "outputs/runs/baseline_YYYYMMDD-HH-MM-SS"

  # 默认评清单里的全部基准。按需取消注释并修改。
  # --bench dpg_bench longtext_bench gedit qwen_image_bench
  # 默认算 tasks，给了参考目录还会算 lpips。只算 LPIPS 时启用下一行。
  # --metrics lpips
  --lpips-net alex                    # alex 或 squeeze
  --device cpu                        # LPIPS 和 CLIP 的计算设备
  # 测 DPG 的 CLIP 分数时，将指标设为 --metrics clip，并启用下一行。
  # --clip-model "/models/clip-vit-large-patch14-336"

  # DPG、LongText、GEdit 的裁判服务
  --judge-model "${JUDGE_MODEL:-Qwen2.5-VL-7B-Instruct}"
  --judge-url "${JUDGE_URL:-http://127.0.0.1:8000/v1}"
  # Qwen-Image-Bench 的 Q-Judger 服务
  --qwen-judge-model "${QWEN_JUDGE_MODEL:-Qwen/Qwen-Image-Bench}"
  --qwen-judge-url "${QWEN_JUDGE_URL:-http://127.0.0.1:8001/v1}"
  --workers 1                         # EvalScope 每批评分的样本数
)

exec "${PYTHON:-python3}" evaluate.py "${args[@]}" "$@"
