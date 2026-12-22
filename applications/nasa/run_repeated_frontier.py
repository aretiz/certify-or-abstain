#!/usr/bin/env python3
"""Repeated, paired subsampling audit for the NASA dependence frontier.

For each dataset, cluster size, and seed, the same time-stratified windows are
used for every score.  Cases that certify under the independent-window model
are checked in two stages:

1. Enumerate feasible moment-polytope vertices (``--starts 0``).  A vertex
   p-value above alpha is an explicit counterexample and needs no nonconvex
   optimizer.
2. Only if no vertex breaks the certificate, run the existing multistart
   optimizer.  A failure found here is numerical evidence; a pass is recorded
   as NO_VIOLATION_FOUND, not as a proof of robust certification.

The script expects ``dependence_frontier.py`` and ``prepare_cluster_counts.py``
from the dependence_frontier_toolkit in the same directory by default.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import binom


@dataclass(frozen=True)
class Case:
    dataset: str
    score: str
    m: int
    seed: int
    scheme: str
    clusters: int
    failures: int
    rate: float
    iid_lower_p: float
    iid_upper_p: float
    iid_p: float
    counts_csv: Path
    result_stem: str


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    repo = here
    parser = argparse.ArgumentParser(
        description="Repeated paired subsampling audit of NASA frontier failures."
    )
    parser.add_argument(
        "--window-scores",
        type=Path,
        default=repo / "outputs/nasa_window_dependence_audit_v1/window_scores.csv",
    )
    parser.add_argument(
        "--dataset-summary",
        type=Path,
        default=repo / "outputs/nasa_window_dependence_audit_v1/dataset_summary.csv",
    )
    parser.add_argument(
        "--frontier-script", type=Path, default=here / "dependence_frontier.py"
    )
    parser.add_argument(
        "--prepare-script", type=Path, default=here / "prepare_cluster_counts.py"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=here / "nasa_frontier_repetitions"
    )
    parser.add_argument("--m-values", nargs="+", type=int, default=[30, 40, 50])
    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Use integer seeds 0,...,seeds-1.",
    )
    parser.add_argument(
        "--scheme",
        choices=["stratified", "uniform"],
        default="stratified",
        help="Stratified selects one random window from each temporal bin.",
    )
    parser.add_argument("--p-lower", type=float, default=0.025)
    parser.add_argument("--p-upper", type=float, default=0.075)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument(
        "--confirm-starts",
        type=int,
        default=20,
        help="Multistart attempts used only after all vertices pass.",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute frontier CSVs instead of resuming existing outputs.",
    )
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"{label} not found: {path}")
    return path


def stable_rng(seed: int, dataset: str, channel: str, m: int, scheme: str):
    key = f"{seed}|{dataset}|{channel}|{m}|{scheme}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    value = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return np.random.default_rng(value)


def select_positions(
    length: int,
    m: int,
    rng: np.random.Generator,
    scheme: str,
) -> np.ndarray:
    if length < m:
        raise ValueError(f"cluster has {length} eligible windows but m={m}")
    if scheme == "uniform":
        return np.sort(rng.choice(length, size=m, replace=False))

    # One randomly selected position per contiguous temporal bin.  This keeps
    # broad time coverage while varying the exact windows across seeds.
    bins = np.array_split(np.arange(length, dtype=int), m)
    return np.asarray([int(rng.choice(part)) for part in bins], dtype=int)


def normalize_inputs(
    window_scores_path: Path, summary_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[str, str, float]]]:
    windows = pd.read_csv(window_scores_path)
    summary = pd.read_csv(summary_path)

    required_windows = {"dataset", "channel_id", "split_role", "step"}
    required_summary = {
        "dataset",
        "score",
        "threshold",
        "calibration_windows",
        "calibration_exceedances",
    }
    missing_w = required_windows - set(windows.columns)
    missing_s = required_summary - set(summary.columns)
    if missing_w:
        raise SystemExit(f"window_scores missing columns: {sorted(missing_w)}")
    if missing_s:
        raise SystemExit(f"dataset_summary missing columns: {sorted(missing_s)}")

    windows = windows.copy()
    summary = summary.copy()
    windows["dataset"] = windows["dataset"].astype(str).str.upper()
    summary["dataset"] = summary["dataset"].astype(str).str.upper()
    windows["split_role"] = windows["split_role"].astype(str).str.lower()
    windows = windows.loc[
        windows["split_role"].str.contains("calib", na=False)
    ].copy()
    windows["step"] = pd.to_numeric(windows["step"], errors="raise")

    specs: list[tuple[str, str, float]] = []
    selected_summary = summary.loc[summary["dataset"].isin(["MSL", "SMAP"])]
    for row in selected_summary.itertuples(index=False):
        dataset = str(row.dataset).upper()
        score = str(row.score)
        if score not in windows.columns:
            continue
        specs.append((dataset, score, float(row.threshold)))

    specs = sorted(set(specs))
    if not specs:
        raise SystemExit("No MSL/SMAP score columns from dataset_summary were found.")

    # Confirm that the frozen thresholds reproduce the published full-data
    # calibration totals before any subsampling occurs.
    errors: list[str] = []
    for dataset, score, threshold in specs:
        rows = windows.loc[windows["dataset"].eq(dataset)]
        values = pd.to_numeric(rows[score], errors="coerce")
        valid = values.notna()
        actual_n = int(valid.sum())
        actual_x = int((values.loc[valid] > threshold).sum())
        srow = summary.loc[
            summary["dataset"].eq(dataset) & summary["score"].astype(str).eq(score)
        ]
        if len(srow) != 1:
            errors.append(f"{dataset}/{score}: expected one summary row, found {len(srow)}")
            continue
        expected_n = int(srow.iloc[0]["calibration_windows"])
        expected_x = int(srow.iloc[0]["calibration_exceedances"])
        if (actual_n, actual_x) != (expected_n, expected_x):
            errors.append(
                f"{dataset}/{score}: recomputed {actual_x}/{actual_n}, "
                f"summary reports {expected_x}/{expected_n}"
            )
    if errors:
        raise SystemExit("Frozen-input validation failed:\n  " + "\n  ".join(errors))

    return windows, summary, specs


def run_checked(command: list[str], log_path: Path) -> None:
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    completed = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        tail = "\n".join(completed.stdout.splitlines()[-30:])
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n{tail}"
        )


def build_cases(
    args: argparse.Namespace,
    windows: pd.DataFrame,
    specs: list[tuple[str, str, float]],
) -> list[Case]:
    raw_dir = args.output_dir / "sampled_rows"
    counts_dir = args.output_dir / "cluster_counts"
    log_dir = args.output_dir / "logs" / "prepare"
    raw_dir.mkdir(parents=True, exist_ok=True)
    counts_dir.mkdir(parents=True, exist_ok=True)

    thresholds = {(dataset, score): threshold for dataset, score, threshold in specs}
    scores_by_dataset: dict[str, list[str]] = {}
    for dataset, score, _ in specs:
        scores_by_dataset.setdefault(dataset, []).append(score)

    cases: list[Case] = []
    for dataset, scores in sorted(scores_by_dataset.items()):
        dataset_rows = windows.loc[windows["dataset"].eq(dataset)].copy()
        dataset_rows = dataset_rows.dropna(subset=scores)
        dataset_rows = dataset_rows.sort_values(["channel_id", "step"])
        grouped = list(dataset_rows.groupby("channel_id", sort=True, observed=True))

        for m in args.m_values:
            if m < 2:
                raise SystemExit("Every m-value must be at least 2.")
            too_short = [(str(channel), len(group)) for channel, group in grouped if len(group) < m]
            if too_short:
                preview = ", ".join(f"{c}:{n}" for c, n in too_short[:8])
                raise SystemExit(f"{dataset}, m={m}: clusters shorter than m: {preview}")

            for seed in range(args.seeds):
                selected_parts: list[pd.DataFrame] = []
                for channel, group in grouped:
                    group = group.sort_values("step")
                    rng = stable_rng(seed, dataset, str(channel), m, args.scheme)
                    positions = select_positions(len(group), m, rng, args.scheme)
                    selected_parts.append(group.iloc[positions])
                selected = pd.concat(selected_parts, ignore_index=True)

                for score in sorted(scores):
                    threshold = thresholds[(dataset, score)]
                    raw = pd.DataFrame(
                        {
                            "channel_id": selected["channel_id"].astype(str),
                            "step": selected["step"],
                            "failure": (
                                pd.to_numeric(selected[score], errors="raise") > threshold
                            ).astype(int),
                        }
                    )
                    stem = (
                        f"{dataset.lower()}__{score}__m{m}__"
                        f"{args.scheme}__seed{seed:03d}"
                    )
                    raw_path = raw_dir / f"{stem}.csv"
                    counts_path = counts_dir / f"{stem}.csv"
                    raw.to_csv(raw_path, index=False)

                    if args.force or not counts_path.is_file():
                        command = [
                            sys.executable,
                            str(args.prepare_script),
                            "--input",
                            str(raw_path),
                            "--output",
                            str(counts_path),
                            "--cluster-column",
                            "channel_id",
                            "--failure-column",
                            "failure",
                            "--order-column",
                            "step",
                            "--per-cluster",
                            str(m),
                        ]
                        run_checked(command, log_dir / f"{stem}.log")

                    clusters = int(raw["channel_id"].nunique())
                    failures = int(raw["failure"].sum())
                    total = clusters * m
                    if len(raw) != total:
                        raise RuntimeError(
                            f"{stem}: selected {len(raw)} rows, expected {total}"
                        )
                    iid_lower = float(binom.sf(failures - 1, total, args.p_lower))
                    iid_upper = float(binom.cdf(failures, total, args.p_upper))
                    iid_p = max(iid_lower, iid_upper)
                    cases.append(
                        Case(
                            dataset=dataset,
                            score=score,
                            m=m,
                            seed=seed,
                            scheme=args.scheme,
                            clusters=clusters,
                            failures=failures,
                            rate=failures / total,
                            iid_lower_p=iid_lower,
                            iid_upper_p=iid_upper,
                            iid_p=iid_p,
                            counts_csv=counts_path,
                            result_stem=stem,
                        )
                    )
    return cases


def read_frontier(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    lower = float(row["lower_boundary_upper_tail"])
    upper = float(row["upper_boundary_lower_tail"])
    vertex = float(row.get("vertex_equivalence_boundary_p", max(lower, upper)))
    gain = float(row.get("max_interior_gain", 0.0))
    return {
        "lower_p": lower,
        "upper_p": upper,
        "p": max(lower, upper),
        "vertex_p": vertex,
        "interior_gain": gain,
    }


def frontier_command(
    args: argparse.Namespace, case: Case, starts: int, output: Path
) -> list[str]:
    return [
        sys.executable,
        str(args.frontier_script),
        "frontier",
        "--csv",
        str(case.counts_csv),
        "--p-lower",
        str(args.p_lower),
        "--p-upper",
        str(args.p_upper),
        "--alpha",
        str(args.alpha),
        "--rho-steps",
        "1",
        "--starts",
        str(starts),
        "--out",
        str(output),
    ]


def evaluate_case(args: argparse.Namespace, case: Case) -> dict[str, object]:
    record: dict[str, object] = {
        "dataset": case.dataset,
        "score": case.score,
        "m": case.m,
        "seed": case.seed,
        "scheme": case.scheme,
        "clusters": case.clusters,
        "failures": case.failures,
        "total_windows": case.clusters * case.m,
        "rate": case.rate,
        "iid_lower_p": case.iid_lower_p,
        "iid_upper_p": case.iid_upper_p,
        "iid_p": case.iid_p,
        "iid_certified": case.iid_p <= args.alpha,
        "vertex_p": np.nan,
        "searched_p": np.nan,
        "interior_gain": np.nan,
        "status": "BASELINE_FAIL",
    }
    if case.iid_p > args.alpha:
        return record

    frontier_dir = args.output_dir / "frontiers"
    log_dir = args.output_dir / "logs" / "frontier"
    frontier_dir.mkdir(parents=True, exist_ok=True)
    vertex_path = frontier_dir / f"{case.result_stem}__vertex.csv"
    if args.force or not vertex_path.is_file():
        run_checked(
            frontier_command(args, case, starts=0, output=vertex_path),
            log_dir / f"{case.result_stem}__vertex.log",
        )
    vertex_result = read_frontier(vertex_path)
    record["vertex_p"] = vertex_result["vertex_p"]
    record["searched_p"] = vertex_result["p"]
    record["interior_gain"] = 0.0

    if vertex_result["vertex_p"] > args.alpha:
        record["status"] = "EXPLICIT_OVERTURN"
        return record

    searched_path = frontier_dir / f"{case.result_stem}__searched.csv"
    if args.force or not searched_path.is_file():
        run_checked(
            frontier_command(
                args, case, starts=args.confirm_starts, output=searched_path
            ),
            log_dir / f"{case.result_stem}__searched.log",
        )
    searched = read_frontier(searched_path)
    record["searched_p"] = searched["p"]
    record["interior_gain"] = searched["interior_gain"]
    if searched["p"] > args.alpha:
        record["status"] = "NUMERICAL_OVERTURN"
    else:
        record["status"] = "NO_VIOLATION_FOUND"
    return record


def q10(series: pd.Series) -> float:
    return float(series.quantile(0.10))


def q90(series: pd.Series) -> float:
    return float(series.quantile(0.90))


def make_summary(records: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    keys = ["m", "dataset", "score", "scheme"]
    for values, group in records.groupby(keys, sort=True, dropna=False):
        m, dataset, score, scheme = values
        iid = group.loc[group["iid_certified"]].copy()
        explicit = int(iid["status"].eq("EXPLICIT_OVERTURN").sum())
        numerical = int(iid["status"].eq("NUMERICAL_OVERTURN").sum())
        unresolved = int(iid["status"].eq("NO_VIOLATION_FOUND").sum())
        denom = len(iid)
        rows.append(
            {
                "m": int(m),
                "dataset": dataset,
                "score": score,
                "scheme": scheme,
                "repetitions": len(group),
                "iid_certified_n": denom,
                "explicit_overturn_n": explicit,
                "numerical_overturn_n": numerical,
                "no_violation_found_n": unresolved,
                "explicit_overturn_fraction_of_iid": explicit / denom if denom else np.nan,
                "any_overturn_fraction_of_iid": (explicit + numerical) / denom
                if denom
                else np.nan,
                "rate_median": float(group["rate"].median()),
                "rate_q10": q10(group["rate"]),
                "rate_q90": q90(group["rate"]),
                "iid_p_median": float(group["iid_p"].median()),
                "vertex_p_median_among_iid": float(iid["vertex_p"].median())
                if denom
                else np.nan,
                "searched_p_median_among_iid": float(iid["searched_p"].median())
                if denom
                else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def print_compact(summary: pd.DataFrame) -> None:
    display = summary[
        [
            "m",
            "dataset",
            "score",
            "iid_certified_n",
            "explicit_overturn_n",
            "numerical_overturn_n",
            "no_violation_found_n",
            "explicit_overturn_fraction_of_iid",
        ]
    ].copy()
    display["explicit_overturn_fraction_of_iid"] = display[
        "explicit_overturn_fraction_of_iid"
    ].map(lambda x: "NA" if pd.isna(x) else f"{x:.3f}")
    print("\nRepeated-subsampling summary")
    print(display.to_string(index=False))


def main() -> None:
    args = parse_args()
    if args.seeds < 1:
        raise SystemExit("--seeds must be positive")
    if args.jobs < 1:
        raise SystemExit("--jobs must be positive")
    if not (0.0 < args.p_lower < args.p_upper < 1.0):
        raise SystemExit("Require 0 < p-lower < p-upper < 1")
    if not (0.0 < args.alpha < 1.0):
        raise SystemExit("--alpha must lie in (0,1)")

    args.window_scores = require_file(args.window_scores, "window scores")
    args.dataset_summary = require_file(args.dataset_summary, "dataset summary")
    args.frontier_script = require_file(args.frontier_script, "frontier script")
    args.prepare_script = require_file(args.prepare_script, "prepare script")
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    windows, _, specs = normalize_inputs(args.window_scores, args.dataset_summary)
    cases = build_cases(args, windows, specs)
    print(
        f"Prepared {len(cases)} paired cases: {args.seeds} seeds, "
        f"m={args.m_values}, scheme={args.scheme}."
    )

    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(evaluate_case, args, case): case for case in cases}
        completed = 0
        for future in as_completed(futures):
            case = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                raise SystemExit(f"Failed at {case.result_stem}: {exc}") from exc
            records.append(record)
            completed += 1
            print(
                f"[{completed:4d}/{len(cases)}] {case.result_stem}: "
                f"{record['status']}"
            )

    detail = pd.DataFrame(records).sort_values(
        ["m", "dataset", "score", "seed"]
    )
    summary = make_summary(detail)
    detail_path = args.output_dir / "repetition_details.csv"
    summary_path = args.output_dir / "repetition_summary.csv"
    manifest_path = args.output_dir / "run_manifest.json"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    manifest = {
        "window_scores": str(args.window_scores),
        "dataset_summary": str(args.dataset_summary),
        "frontier_script": str(args.frontier_script),
        "m_values": args.m_values,
        "seeds": args.seeds,
        "scheme": args.scheme,
        "p_lower": args.p_lower,
        "p_upper": args.p_upper,
        "alpha": args.alpha,
        "confirm_starts": args.confirm_starts,
        "jobs": args.jobs,
        "status_definitions": {
            "BASELINE_FAIL": "The independent-window equivalence test did not certify.",
            "EXPLICIT_OVERTURN": "A feasible three-point vertex exceeded alpha.",
            "NUMERICAL_OVERTURN": "Multistart search found a feasible violation.",
            "NO_VIOLATION_FOUND": "Search found no violation; this is not a proof of robust certification.",
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print_compact(summary)
    print(f"\nDetails: {detail_path}")
    print(f"Summary: {summary_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
