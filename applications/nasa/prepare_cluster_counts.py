#!/usr/bin/env python3
"""Aggregate row-level binary outcomes into equal-size cluster counts.

The output is accepted directly by ``dependence_frontier.py frontier``.
Inputs may be CSV or NPZ.  A cluster is a series for time-series data or a
prompt for repeated-generation LLM data.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def parse_filter_value(raw: str, exemplar: Any) -> Any:
    exemplar = scalar(exemplar)
    if isinstance(exemplar, (bool, np.bool_)):
        return raw.strip().lower() in {"1", "true", "yes", "y"}
    if isinstance(exemplar, (int, np.integer)):
        return int(raw)
    if isinstance(exemplar, (float, np.floating)):
        return float(raw)
    return raw


def read_npz(args: argparse.Namespace) -> list[dict[str, Any]]:
    data = np.load(args.input, allow_pickle=True)
    required = {args.cluster_column, args.failure_column}
    if args.order_column:
        required.add(args.order_column)
    if args.filter_column:
        required.add(args.filter_column)
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"NPZ is missing arrays: {sorted(missing)}")

    lengths = {len(data[name]) for name in required}
    if len(lengths) != 1:
        raise ValueError("Selected NPZ arrays have different lengths")

    rows: list[dict[str, Any]] = []
    for i in range(next(iter(lengths))):
        row = {name: scalar(data[name][i]) for name in required}
        rows.append(row)
    return rows


def read_csv_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    with Path(args.input).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header")
        required = {args.cluster_column, args.failure_column}
        if args.order_column:
            required.add(args.order_column)
        if args.filter_column:
            required.add(args.filter_column)
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")
        return [dict(row) for row in reader]


def is_failure(value: Any, threshold: float | None, direction: str) -> int:
    if threshold is not None:
        number = float(value)
        comparisons = {
            "gt": number > threshold,
            "ge": number >= threshold,
            "lt": number < threshold,
            "le": number <= threshold,
        }
        return int(comparisons[direction])

    if isinstance(value, (bool, np.bool_)):
        return int(value)
    text = str(scalar(value)).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return 1
    if text in {"0", "false", "no", "n"}:
        return 0
    try:
        number = float(text)
    except ValueError as error:
        raise ValueError(f"Failure value is not binary: {value!r}") from error
    if number not in (0.0, 1.0):
        raise ValueError(
            f"Failure value {value!r} is not binary; provide --threshold"
        )
    return int(number)


def order_key(value: Any) -> tuple[int, Any]:
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))


def aggregate(args: argparse.Namespace) -> dict[str, Any]:
    suffix = Path(args.input).suffix.lower()
    if suffix == ".npz":
        rows = read_npz(args)
    elif suffix in {".csv", ".tsv"}:
        if suffix == ".tsv":
            raise ValueError("TSV is not supported; convert it to CSV first")
        rows = read_csv_rows(args)
    else:
        raise ValueError("Input must be .csv or .npz")

    if not rows:
        raise ValueError("Input contains no rows")

    if args.filter_column:
        target = parse_filter_value(args.filter_value, rows[0][args.filter_column])
        rows = [row for row in rows if scalar(row[args.filter_column]) == target]
        if not rows:
            raise ValueError("No rows remain after filtering")

    grouped: dict[str, list[tuple[Any, int]]] = defaultdict(list)
    for row_number, row in enumerate(rows):
        cluster = str(scalar(row[args.cluster_column]))
        failure = is_failure(
            row[args.failure_column], args.threshold, args.failure_if
        )
        order = row[args.order_column] if args.order_column else row_number
        grouped[cluster].append((order, failure))

    if args.per_cluster is not None:
        short = [key for key, values in grouped.items() if len(values) < args.per_cluster]
        if short:
            raise ValueError(
                f"{len(short)} clusters have fewer than --per-cluster "
                f"{args.per_cluster} rows; choose a smaller value"
            )

    output_rows: list[dict[str, Any]] = []
    for cluster, values in sorted(grouped.items(), key=lambda item: item[0]):
        values.sort(key=lambda item: order_key(item[0]))
        if args.per_cluster is not None:
            values = values[: args.per_cluster]
        output_rows.append(
            {
                "cluster_id": cluster,
                "failures": sum(value for _, value in values),
                "trials": len(values),
            }
        )

    sizes = np.array([row["trials"] for row in output_rows], dtype=int)
    if len(set(sizes.tolist())) != 1:
        raise ValueError(
            "Cluster sizes are unequal. Re-run with --per-cluster M, where M "
            "does not exceed the smallest cluster size. Predeclare the ordering."
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("cluster_id", "failures", "trials")
        )
        writer.writeheader()
        writer.writerows(output_rows)

    return {
        "output": str(out.resolve()),
        "clusters": len(output_rows),
        "trials_per_cluster": int(sizes[0]),
        "total_trials": int(sizes.sum()),
        "total_failures": int(sum(row["failures"] for row in output_rows)),
        "failure_rate": float(
            sum(row["failures"] for row in output_rows) / sizes.sum()
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create equal-size cluster counts from row-level outcomes."
    )
    parser.add_argument("--input", required=True, help="row-level CSV or NPZ")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cluster-column", required=True)
    parser.add_argument("--failure-column", required=True)
    parser.add_argument("--order-column")
    parser.add_argument("--filter-column")
    parser.add_argument("--filter-value")
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--failure-if", choices=("gt", "ge", "lt", "le"), default="gt"
    )
    parser.add_argument(
        "--per-cluster",
        type=int,
        help="retain the first M ordered rows in every cluster",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if bool(args.filter_column) != bool(args.filter_value is not None):
        parser.error("Provide both --filter-column and --filter-value")
    if args.per_cluster is not None and args.per_cluster < 2:
        parser.error("--per-cluster must be at least 2")
    try:
        summary = aggregate(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
