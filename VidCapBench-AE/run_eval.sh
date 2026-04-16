#!/usr/bin/env bash
set -euo pipefail

#MODEL_PATH="Model/ASID-Captioner-3B"
#使用绝对路径

MODEL_PATH="/data/lzq/code/project/acoustic-focs/model/Qwen2.5-Omni-7B"
OUTPUT_DIR="./output7/"

# 生成视频描述

#视频的绝对路径
Video_DIR="/data/lzq/code/project/acoustic-focs/ASID-Caption-main/eval_scripts/VidCapBench-AE/data/videos"
mkdir -p "$OUTPUT_DIR"
#使用0，1号GPU，或者通过外部环境变量覆盖
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

if [[ ! -d "$MODEL_PATH" ]]; then
   echo "模型路径不存在: $MODEL_PATH"
   exit 1
fi

if [[ ! -d "$Video_DIR" ]]; then
   echo "视频目录不存在: $Video_DIR"
   exit 1
fi

python generate_caption.py \
   --video_dir "$Video_DIR" \
   --model_path "$MODEL_PATH" \
   --result_dir "$OUTPUT_DIR" \
   --num_gpus 1 \
#进行小批量评估
FULL_CAPTION_PATH="$OUTPUT_DIR/model_caption.jsonl"
SUBSET_CAPTION_PATH="$OUTPUT_DIR/model_caption_sub.jsonl"

 if [[ ! -f "$FULL_CAPTION_PATH" ]]; then
 	echo "输入文件不存在: $FULL_CAPTION_PATH"
	exit 1
fi


# ===================== 【关键】eval小批量核心代码 =====================
# 截取 前10条 数据做评估（数字10改成你想要的小批量数量：5/20/50都行）
head -n 10 "$FULL_CAPTION_PATH" > "$SUBSET_CAPTION_PATH"
echo "已生成小批量评估文件：$SUBSET_CAPTION_PATH（共10条）"

# 2. 评估：只加载子集文件（小批量评估）
# python eval.py \
#    --caption_path "$SUBSET_CAPTION_PATH" 

#全量评估
#python eval.py \
#   --caption_path "$FULL_CAPTION_PATH"
