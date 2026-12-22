#!/usr/bin/env python3
"""Finite-sample Bernstein audit for independent equal-sized clusters."""

import argparse
import csv
import json
import math
from pathlib import Path


LOWER = 0.025
UPPER = 0.075
ALPHA = 0.01

KAPPA_GRID = [
    0.0, 0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01,
    0.015, 0.02, 0.025, 0.03, 0.05, 0.10, 0.20, 0.50,
    0.68, 1.0,
]

CASES = [
    ("ptbxl_pooled_10_positions_secondary", 1877, 10, 1011, 0.101279),
    ("qwen32b_gsm8k", 180, 50, 436, 0.679867),
    ("smap_abs_m30", 42, 30, 54, 0.055298),
    ("smap_rolling_m30", 42, 30, 53, 0.053892),
    ("msl_abs_m30", 22, 30, 31, 0.030083),
    ("msl_rolling_m30", 22, 30, 34, 0.099664),
]


def one_sided_bound(total, cluster_size, p, deviation, upper_range, kappa):
    if deviation <= 0:
        return 1.0
    variance = (
        total * p * (1.0 - p)
        * (1.0 + (cluster_size - 1.0) * kappa)
    )
    denominator = 2.0 * (
        variance + upper_range * deviation / 3.0
    )
    return math.exp(-(deviation * deviation) / denominator)


def bounds(clusters, cluster_size, observed, kappa):
    total = clusters * cluster_size
    lower = one_sided_bound(
        total,
        cluster_size,
        LOWER,
        observed - total * LOWER,
        cluster_size * (1.0 - LOWER),
        kappa,
    )
    upper = one_sided_bound(
        total,
        cluster_size,
        UPPER,
        total * UPPER - observed,
        cluster_size * UPPER,
        kappa,
    )
    return lower, upper, max(lower, upper)


def continuous_threshold(clusters, cluster_size, observed):
    if bounds(clusters, cluster_size, observed, 0.0)[2] > ALPHA:
        return None
    if bounds(clusters, cluster_size, observed, 1.0)[2] <= ALPHA:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(100):
        middle = (low + high) / 2.0
        if bounds(clusters, cluster_size, observed, middle)[2] <= ALPHA:
            low = middle
        else:
            high = middle
    return low


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("cluster_bernstein_bounds_v1"),
    )
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    results = []

    for name, clusters, cluster_size, observed, empirical_icc in CASES:
        at_empirical = bounds(
            clusters, cluster_size, observed, empirical_icc
        )
        at_one = bounds(clusters, cluster_size, observed, 1.0)
        certified_grid = [
            kappa for kappa in KAPPA_GRID
            if bounds(clusters, cluster_size, observed, kappa)[2] <= ALPHA
        ]
        result = {
            "case": name,
            "clusters": clusters,
            "cluster_size": cluster_size,
            "observed": observed,
            "total": clusters * cluster_size,
            "empirical_icc": empirical_icc,
            "lower_bound_at_empirical_icc": at_empirical[0],
            "upper_bound_at_empirical_icc": at_empirical[1],
            "maximum_bound_at_empirical_icc": at_empirical[2],
            "maximum_bound_at_kappa_1": at_one[2],
            "largest_certified_grid_kappa": (
                max(certified_grid) if certified_grid else None
            ),
            "continuous_kappa_threshold": continuous_threshold(
                clusters, cluster_size, observed
            ),
            "certified_at_empirical_icc": at_empirical[2] <= ALPHA,
        }
        results.append(result)

    payload = {
        "contract": {
            "lower": LOWER,
            "upper": UPPER,
            "alpha": ALPHA,
        },
        "kappa_grid": KAPPA_GRID,
        "results": results,
    }
    (output / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )

    with (output / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
