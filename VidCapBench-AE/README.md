# VidCapBench-AE Eval Bundle

This folder is a self-contained VidCapBench-AE evaluation bundle extracted from the original eval_scripts/VidCapBench-AE directory.

## Included files

- data/VidCapBench-AE_QA.jsonl: official QA pairs used by the evaluator.
- eval.py: main evaluation CLI.
- eval_resume.py: resume-oriented wrapper that continues from existing JSONL outputs.
- run_eval.sh: shell entry for a normal evaluation run.
- run_resume.sh: shell entry for resuming from existing outputs.
- requirements.txt: minimal Python dependencies.

## Input expectations

The caption JSONL should contain one JSON object per line. The evaluator matches rows by trying video_id, video_dir, video_path, and file stem fallbacks.

Supported caption fields:

- model_generation
- caption

Supported identifier fields:

- video_id
- video_dir
- video_path

## Install

Use your existing environment or install the evaluator dependencies:

```bash
pip install -r requirements.txt
```

If you load the judge model with Transformers device_map=auto, accelerate is required.

## Judge model

The original script hardcoded a local Llama-3 path. That has been removed.

Set the judge model in either of these ways:

```bash
export VIDCAPBENCH_JUDGE_MODEL=/path/to/Meta-Llama-3-8B-Instruct
```

or:

```bash
bash run_eval.sh --judge-model-path /path/to/Meta-Llama-3-8B-Instruct --caption-path /path/to/model_caption.jsonl
```

## Run evaluation

Example smoke test:

```bash
export VIDCAPBENCH_JUDGE_MODEL=/path/to/Meta-Llama-3-8B-Instruct
bash run_eval.sh --caption-path /path/to/model_caption.jsonl --limit 10
```

Equivalent direct Python command:

```bash
python eval.py \
  --caption_path /path/to/model_caption.jsonl \
  --qa_path ./data/VidCapBench-AE_QA.jsonl \
  --judge_model_path /path/to/Meta-Llama-3-8B-Instruct \
  --output_dir ./output \
  --limit 10
```

## Resume evaluation

If *_pred_ans.jsonl or *_pred_correctness.jsonl already exists, resume only the missing part:

```bash
export VIDCAPBENCH_JUDGE_MODEL=/path/to/Meta-Llama-3-8B-Instruct
bash run_resume.sh --output-dir ./output
```

Default resume behavior only continues correctness judging. To resume both answer generation and correctness judging:

```bash
bash run_resume.sh --all --output-dir ./output
```

## Outputs

Given model_caption.jsonl, the evaluator writes these files into the output directory:

- model_caption_pred_ans.jsonl
- model_caption_pred_correctness.jsonl
- model_caption_results.json
- model_caption_results.log

## What changed from the original version

- Removed the hardcoded judge model path.
- Made the default QA path point to data/VidCapBench-AE_QA.jsonl inside this bundle.
- Avoided loading the judge model at import time.
- Replaced the O(N*M) caption-to-QA scan with indexed matching.
- Moved token counting to CPU instead of forcing CUDA.
- Kept resume support while deduplicating metrics by video key.
