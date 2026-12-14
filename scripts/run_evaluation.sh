#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

args=(
  --run-dir "outputs/runs/baseline_YYYYMMDD-HH-MM-SS"    # 换成推理实际打印的目录
  # 做配对评测时，上一行填量化运行目录，下一行填对应的浮点运行目录。
  # --reference-dir "outputs/runs/baseline_YYYYMMDD-HH-MM-SS"
  # 也可在命令行传入 --run-dir outputs/runs/quant_... --reference-dir outputs/runs/baseline_...

  # 默认评清单里的全部基准。按需取消注释并修改。
  # --bench dpg_bench longtext_bench gedit qwen_image_bench
  # 默认算 tasks，给了参考目录还会算 lpips。只算 LPIPS 时启用下一行。
  # --metrics lpips
  --device cuda                        # LPIPS 和 CLIP 的计算设备

  --lpips-net alex                     # alex 或 squeeze
  # --metrics 包含 clip 时，从这个目录读取 CLIP 模型和处理器。
  --clip-model "/data3/jiangyikun/AIGC/models/clip-vit-large-patch14-336"

  # 裁判服务用权重的绝对路径作为服务模型名。DPG、LongText、GEdit 共用第一个服务。
  --judge-model "${JUDGE_MODEL:-/models/Qwen2.5-VL-7B-Instruct}"
  --judge-url "${JUDGE_URL:-http://127.0.0.1:8000/v1}"
  # Qwen-Image-Bench 的 Q-Judger 服务
  --qwen-judge-model "${QWEN_JUDGE_MODEL:-/models/Qwen-Image-Bench}"
  --qwen-judge-url "${QWEN_JUDGE_URL:-http://127.0.0.1:8001/v1}"
  --workers 1                         # EvalScope 每批评分的样本数
)

exec "${PYTHON:-python3}" evaluate.py "${args[@]}" "$@"
