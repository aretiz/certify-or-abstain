#!/usr/bin/env python3
"""Reduce repeated LLM generations to fixed-m prompt-level failure counts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--prompt-column", default="prompt_id")
    parser.add_argument("--replicate-column", default="replicate")
    parser.add_argument("--failure-column", default="failed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    return parser.parse_args()


def exchangeable_pairwise_correlation(groups, m):
    values = np.concatenate(groups)
    p = float(values.mean())
    if m < 2 or p <= 0 or p >= 1:
        return float("nan")
    pair_products = []
    for group in groups:
        failures = float(group.sum())
        pair_products.append(failures * (failures - 1) / (m * (m - 1)))
    joint = float(np.mean(pair_products))
    return (joint - p * p) / (p * (1 - p))


def main():
    args = arguments()
    frame = pd.read_csv(args.generations)
    required = {
        args.prompt_column,
        args.replicate_column,
        args.failure_column,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"Missing columns: {missing}")
    if "status" in frame:
        errors = frame[frame["status"] != "ok"]
        if len(errors):
            print(f"Excluding {len(errors)} generation-error rows")
        frame = frame[frame["status"] == "ok"].copy()
    frame[args.failure_column] = frame[args.failure_column].astype(int)
    if not frame[args.failure_column].isin([0, 1]).all():
        raise SystemExit("failure column must be binary")
    if frame.duplicated([args.prompt_column, args.replicate_column]).any():
        raise SystemExit("Duplicate prompt/replicate rows found")

    rows = []
    arrays = []
    excluded = []
    for prompt_id, group in frame.groupby(args.prompt_column, sort=True):
        group = group.sort_values(args.replicate_column)
        if len(group) < args.m:
            excluded.append({"prompt_id": str(prompt_id), "available": len(group)})
            continue
        selected = group.iloc[: args.m]
        failures = selected[args.failure_column].to_numpy(dtype=int)
        arrays.append(failures)
        rows.append(
            {
                "cluster_id": str(prompt_id),
                "total": args.m,
                "failures": int(failures.sum()),
                "failure_rate": float(failures.mean()),
            }
        )
    if not rows:
        raise SystemExit("No prompt has enough successful generations")
    output = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False)
    summary_path = args.summary or args.out.with_suffix(".summary.json")
    summary = {
        "source": str(args.generations.resolve()),
        "clusters": len(output),
        "cluster_size": args.m,
        "failures": int(output["failures"].sum()),
        "failure_rate": float(output["failures"].sum() / (len(output) * args.m)),
        "empirical_exchangeable_pairwise_correlation": exchangeable_pairwise_correlation(arrays, args.m),
        "excluded_incomplete_prompts": excluded,
        "warning": (
            "Prompt independence and common-law exchangeability are design assumptions, "
            "not consequences of this preprocessing step."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote: {args.out.resolve()}")


if __name__ == "__main__":
    main()
