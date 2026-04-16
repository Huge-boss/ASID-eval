#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import eval as base_eval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume VidCapBench-AE evaluation from existing outputs")
    parser.add_argument("--caption_path", required=True, help="Path to model_caption.jsonl")
    parser.add_argument("--qa_path", default=str(base_eval.DEFAULT_QA_PATH), help="Path to QA JSONL")
    parser.add_argument(
        "--judge_model_path",
        default=base_eval.DEFAULT_JUDGE_MODEL,
        help="Path or model id for the local judge model, or set VIDCAPBENCH_JUDGE_MODEL",
    )
    parser.add_argument("--output_dir", default=None, help="Directory to store evaluation outputs")
    parser.add_argument("--pred_ans_path", default=None, help="Optional path for predicted-answer JSONL")
    parser.add_argument("--pred_correct_path", default=None, help="Optional path for judged-correctness JSONL")
    parser.add_argument("--results_json_path", default=None, help="Optional path for metrics JSON")
    parser.add_argument("--results_log_path", default=None, help="Optional path for metrics log")
    parser.add_argument("--tokenizer_model", default="google/flan-t5-base", help="Tokenizer used for conciseness")
    parser.add_argument("--torch_dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--device_map", default="auto", help="Transformers device_map value")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Judge model generation length")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N caption rows")
    parser.add_argument("--skip_pred_ans", action="store_true", help="Skip answer-generation resume stage")
    parser.add_argument("--skip_pred_correct", action="store_true", help="Skip correctness-judging resume stage")
    parser.add_argument("--trust_remote_code", action="store_true", help="Pass trust_remote_code to transformers")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    caption_path = Path(args.caption_path)
    qa_path = Path(args.qa_path)

    if not caption_path.exists():
        raise SystemExit(f"caption file not found: {caption_path}")
    if not qa_path.exists() and not args.skip_pred_ans:
        raise SystemExit(f"qa file not found: {qa_path}")

    pred_ans_path, pred_correct_path, results_json_path, results_log_path = base_eval.prepare_paths(args)
    captions = base_eval.load_jsonl(caption_path)

    judge_model = base_eval.build_model_if_needed(args)

    if not args.skip_pred_ans:
        assert judge_model is not None
        qa_rows = base_eval.load_jsonl(qa_path)
        qa_index = base_eval.build_qa_index(qa_rows)
        base_eval.answer_questions(captions, qa_index, judge_model, pred_ans_path, resume=True, limit=args.limit)

    pred_ans_rows = base_eval.load_jsonl(pred_ans_path)
    if not args.skip_pred_correct:
        assert judge_model is not None
        base_eval.judge_predictions(pred_ans_rows, judge_model, pred_correct_path, resume=True, limit=args.limit)

    pred_correct_rows = base_eval.load_jsonl(pred_correct_path)
    rows_for_tokens = captions[: args.limit] if args.limit is not None else captions
    avg_token_num = base_eval.average_token_count(rows_for_tokens, args.tokenizer_model)
    results = base_eval.calculate_metrics(pred_correct_rows, avg_token_num)
    base_eval.write_results(results, results_json_path, results_log_path)

    print("[INFO] Resume complete.")
    print(f"[INFO] qa_path={qa_path}")
    print(f"[INFO] pred_ans_path={pred_ans_path}")
    print(f"[INFO] pred_correct_path={pred_correct_path}")
    print(f"[INFO] results_json_path={results_json_path}")
    print(f"[INFO] results_log_path={results_log_path}")


if __name__ == "__main__":
    main()
