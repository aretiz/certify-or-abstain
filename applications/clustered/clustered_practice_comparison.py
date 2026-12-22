#!/usr/bin/env python3
"""Compare the finite-sample audit with standard cluster-level practice.

Inputs are cluster-count CSVs already produced by the frozen application
pipelines.  No model fitting or raw-data download is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t


LOWER = 0.025
UPPER = 0.075
ALPHA = 0.01


def read_counts(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    fields = set(rows[0])
    failure_name = next(
        (name for name in ("failures", "failure_count", "events") if name in fields),
        None,
    )
    total_name = next(
        (name for name in ("trials", "total", "cluster_size") if name in fields),
        None,
    )
    if failure_name is None or total_name is None:
        raise ValueError(
            f"{path} needs failures and trials/total columns; found {sorted(fields)}"
        )
    failures = np.asarray([int(row[failure_name]) for row in rows], dtype=np.int64)
    totals = np.asarray([int(row[total_name]) for row in rows], dtype=np.int64)
    if np.any(totals <= 1) or np.any(failures < 0) or np.any(failures > totals):
        raise ValueError(f"invalid cluster counts in {path}")
    if np.unique(totals).size != 1:
        raise ValueError(f"unequal cluster sizes are not supported: {path}")
    return failures, totals


def empirical_icc(failures: np.ndarray, totals: np.ndarray) -> float:
    """Plug-in average pairwise correlation used in the Qwen audit."""
    total = int(totals.sum())
    events = int(failures.sum())
    p_hat = events / total
    if p_hat in (0.0, 1.0):
        return float("nan")
    ordered_pairs = float(np.sum(failures * (failures - 1)))
    possible_pairs = float(np.sum(totals * (totals - 1)))
    joint = ordered_pairs / possible_pairs
    return (joint - p_hat * p_hat) / (p_hat * (1.0 - p_hat))


def cluster_tost(failures: np.ndarray, totals: np.ndarray) -> dict[str, object]:
    rates = failures / totals
    groups = len(rates)
    estimate = float(rates.mean())
    standard_error = float(rates.std(ddof=1) / math.sqrt(groups))
    if standard_error == 0.0:
        lower_p = 0.0 if estimate > LOWER else 1.0
        upper_p = 0.0 if estimate < UPPER else 1.0
        critical = 0.0
    else:
        degrees = groups - 1
        lower_p = float(student_t.sf((estimate - LOWER) / standard_error, degrees))
        upper_p = float(student_t.sf((UPPER - estimate) / standard_error, degrees))
        critical = float(student_t.ppf(1.0 - ALPHA, degrees))
    return {
        "estimate": estimate,
        "cluster_standard_error": standard_error,
        "lower_p": lower_p,
        "upper_p": upper_p,
        "p_value": max(lower_p, upper_p),
        "confidence_interval_98": [
            estimate - critical * standard_error,
            estimate + critical * standard_error,
        ],
        "certified": bool(lower_p < ALPHA and upper_p < ALPHA),
        "warning": "Asymptotic cluster-t comparison, not a finite-sample guarantee.",
    }


def cluster_bootstrap(
    failures: np.ndarray,
    totals: np.ndarray,
    draws: int,
    seed: int,
) -> dict[str, object]:
    rates = failures / totals
    groups = len(rates)
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=float)
    block = 5000
    for start in range(0, draws, block):
        stop = min(start + block, draws)
        indices = rng.integers(0, groups, size=(stop - start, groups))
        means[start:stop] = rates[indices].mean(axis=1)
    low, high = np.quantile(means, [ALPHA, 1.0 - ALPHA])
    return {
        "draws": draws,
        "seed": seed,
        "percentile_interval_98": [float(low), float(high)],
        "certified": bool(low > LOWER and high < UPPER),
        "warning": "Descriptive cluster bootstrap comparator, not an exact test.",
    }


def analyse(name: str, path: Path, draws: int, seed: int) -> dict[str, object]:
    failures, totals = read_counts(path)
    result = {
        "case": name,
        "source": path.name,
        "clusters": int(len(failures)),
        "cluster_size": int(totals[0]),
        "failures": int(failures.sum()),
        "total": int(totals.sum()),
        "rate": float(failures.sum() / totals.sum()),
        "empirical_average_pairwise_correlation": float(
            empirical_icc(failures, totals)
        ),
        "cluster_tost": cluster_tost(failures, totals),
        "cluster_bootstrap": cluster_bootstrap(failures, totals, draws, seed),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nasa-dir", type=Path, required=True)
    parser.add_argument("--ptb", type=Path, default=None)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20260925)
    args = parser.parse_args()

    nasa_files = sorted(args.nasa_dir.glob("*__m30.csv"))
    if len(nasa_files) != 4:
        raise SystemExit(
            f"expected four NASA m30 count files in {args.nasa_dir}, found {len(nasa_files)}"
        )
    cases = [(path.stem, path) for path in nasa_files]
    cases.extend([
        ("ptbxl_pooled_10_positions_secondary", args.ptb),
        ("qwen32b_gsm8k", args.qwen),
    ])

    results = [
        analyse(name, path, args.bootstrap_draws, args.seed + index)
        for index, (name, path) in enumerate(cases)
        if path is not None          # the PTB-XL per-patient file is optional; seeds stay fixed per case
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps({"results": results}, indent=2) + "\n")

    csv_path = args.output_dir / "summary.csv"
    fields = [
        "case", "clusters", "cluster_size", "failures", "total", "rate",
        "empirical_icc", "cluster_tost_p", "cluster_tost_certified",
        "bootstrap_lower", "bootstrap_upper", "bootstrap_certified",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            tost = result["cluster_tost"]
            boot = result["cluster_bootstrap"]
            writer.writerow({
                "case": result["case"],
                "clusters": result["clusters"],
                "cluster_size": result["cluster_size"],
                "failures": result["failures"],
                "total": result["total"],
                "rate": result["rate"],
                "empirical_icc": result["empirical_average_pairwise_correlation"],
                "cluster_tost_p": tost["p_value"],
                "cluster_tost_certified": tost["certified"],
                "bootstrap_lower": boot["percentile_interval_98"][0],
                "bootstrap_upper": boot["percentile_interval_98"][1],
                "bootstrap_certified": boot["certified"],
            })

    for path in (summary_path, csv_path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(digest, path.name)
    print("\n" + csv_path.read_text(), end="")


if __name__ == "__main__":
    main()
