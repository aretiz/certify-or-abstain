#!/usr/bin/env python3
"""Freeze an exact-answer GSM8K prompt subset using Hugging Face datasets."""

import argparse
import re
from pathlib import Path

import pandas as pd


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--prompts", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--out", type=Path, default=Path("llm_arw/gsm8k_prompts.csv"))
    return parser.parse_args()


def final_answer(answer_text):
    match = re.search(r"####\s*([^\n]+)", str(answer_text))
    if not match:
        raise ValueError(f"Could not extract GSM8K answer: {answer_text!r}")
    return match.group(1).strip().replace(",", "")


def main():
    args = arguments()
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit("Install optional dependency: pip install datasets") from error

    dataset = load_dataset("openai/gsm8k", "main", split=args.split)
    if args.start < 0 or args.start + args.prompts > len(dataset):
        raise SystemExit(
            f"Requested rows [{args.start}, {args.start + args.prompts}); "
            f"split contains {len(dataset)}"
        )
    selected = dataset.shuffle(seed=args.seed).select(
        range(args.start, args.start + args.prompts)
    )
    rows = []
    for offset, item in enumerate(selected):
        index = args.start + offset
        rows.append(
            {
                "prompt_id": f"gsm8k_{args.split}_{index:04d}",
                "prompt": (
                    str(item["question"]).strip()
                    + "\nSolve the problem. End with exactly: FINAL: <number>"
                ),
                "expected_answer": final_answer(item["answer"]),
                "task": "gsm8k",
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Wrote frozen GSM8K subset: {args.out.resolve()}")


if __name__ == "__main__":
    main()
