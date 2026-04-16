#!/usr/bin/env bash
set -euo pipefail
# 评估脚本：在生成的字幕基础上，评估QA正确率
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
#默认使用output3目录下的model_caption.jsonl，如果需要评估其他目录或文件，可以通过命令行参数覆盖
OUTPUT_DIR="${SCRIPT_DIR}/output3"

CAPTION_PATH=""

QA_PATH="code/VidCapBench-AE/data/VidCapBench-AE_QA.jsonl"
RESUME_ALL=0
#使用1卡
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
usage() {
  cat <<'EOF'
Usage:
  bash run_resume.sh [options]

Options:
  --output-dir PATH     Output directory containing model_caption*.jsonl (default: ./output3)
  --caption-path PATH   Explicit caption file path (default: <output-dir>/model_caption.jsonl)
  --qa-path PATH        QA file path (default: code/VidCapBench-AE/data/VidCapBench-AE_QA.jsonl)
  --all                 Resume both pred_ans and pred_correctness
                        (default behavior is only resume pred_correctness)
  -h, --help            Show this help

Examples:
  bash run_resume.sh
  bash run_resume.sh --output-dir ./output5
  bash run_resume.sh --all --output-dir ./output3
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --caption-path)
      CAPTION_PATH="$2"
      shift 2
      ;;
    --qa-path)
      QA_PATH="$2"
      shift 2
      ;;
    --all)
      RESUME_ALL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$CAPTION_PATH" ]]; then
  CAPTION_PATH="${OUTPUT_DIR}/model_caption.jsonl"
fi

if [[ ! -f "$CAPTION_PATH" ]]; then
  echo "[ERROR] Caption file not found: $CAPTION_PATH"
  exit 1
fi

if [[ ! -f "$QA_PATH" ]]; then
  echo "[ERROR] QA file not found: $QA_PATH"
  exit 1
fi

CMD=(python "${SCRIPT_DIR}/eval_resume.py" --caption_path "$CAPTION_PATH" --qa_path "$QA_PATH")
if [[ "$RESUME_ALL" -eq 0 ]]; then
  CMD+=(--skip_pred_ans)
fi

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}"
