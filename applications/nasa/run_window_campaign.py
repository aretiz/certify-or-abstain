#!/usr/bin/env python3
"""Audit the iid-window assumption on the NASA SMAP/MSL benchmark.

This is a post-hoc diagnostic campaign, not a confirmatory detector result.
It deliberately compares a naive exact binomial analysis that treats every
time point as independent with a whole-telemetry-channel cluster bootstrap.

The script can clone the public Telemanom repository, construct leakage-free
AR innovation scores, remove expert-labelled anomalous test windows, evaluate
raw and overlapping-window scores, produce paper-ready tables/figures, and
seal every output with SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta, chi2


SOURCE_REPOSITORY = "https://github.com/khundman/telemanom.git"
SOURCE_PAPER = "https://arxiv.org/abs/1802.04431"
DEFAULT_TARGET = (0.025, 0.075)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def repository_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def ensure_source(root: Path, download: bool) -> Path:
    metadata = root / "labeled_anomalies.csv"
    train = root / "data" / "train"
    test = root / "data" / "test"
    if metadata.is_file() and train.is_dir() and test.is_dir():
        return root
    if not download:
        raise RuntimeError(
            f"Telemanom data not found at {root}. Re-run with --download or "
            "pass --telemanom-root PATH."
        )
    require(not root.exists(), f"Refusing to overwrite incomplete path: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", SOURCE_REPOSITORY, str(root)],
        check=True,
    )
    if not (metadata.is_file() and train.is_dir() and test.is_dir()):
        raise RuntimeError(
            "Repository clone completed but data arrays are absent. Install "
            "Git LFS, run `git -C PATH lfs pull`, then re-run without "
            "--download."
        )
    return root


def parse_sequences(value: object) -> list[tuple[int, int]]:
    parsed = ast.literal_eval(str(value))
    result: list[tuple[int, int]] = []
    for item in parsed:
        require(len(item) == 2, f"Invalid anomaly interval: {item}")
        start, end = int(item[0]), int(item[1])
        require(0 <= start <= end, f"Invalid anomaly interval: {item}")
        result.append((start, end))
    return result


def load_channel_metadata(root: Path) -> pd.DataFrame:
    frame = pd.read_csv(root / "labeled_anomalies.csv")
    rename = {}
    if "chan_id" in frame and "channel_id" not in frame:
        rename["chan_id"] = "channel_id"
    frame.rename(columns=rename, inplace=True)
    required = {"channel_id", "spacecraft", "anomaly_sequences"}
    present = set(frame.columns)
    require(required.issubset(present), f"Missing metadata columns: {required-present}")

    # Some historical copies contain duplicate channel rows. Union their
    # labelled intervals rather than silently selecting one row.
    records = []
    for (channel, spacecraft), group in frame.groupby(
        ["channel_id", "spacecraft"], sort=True
    ):
        intervals: set[tuple[int, int]] = set()
        for value in group["anomaly_sequences"]:
            intervals.update(parse_sequences(value))
        records.append(
            {
                "channel_id": str(channel),
                "spacecraft": str(spacecraft).upper(),
                "anomaly_sequences": sorted(intervals),
                "source_rows": int(len(group)),
            }
        )
    return pd.DataFrame(records)


def load_target(path: Path) -> np.ndarray:
    require(path.is_file(), f"Missing array: {path}")
    try:
        array = np.load(path, allow_pickle=False)
    except ValueError as exc:
        prefix = path.read_bytes()[:120]
        if b"git-lfs.github.com/spec" in prefix:
            raise RuntimeError(
                f"{path} is a Git LFS pointer. Run `git -C {path.parents[2]} "
                "lfs pull`."
            ) from exc
        raise
    if array.ndim == 1:
        target = array
    else:
        require(array.ndim == 2 and array.shape[1] >= 1, f"Unexpected shape: {path} {array.shape}")
        target = array[:, 0]
    target = np.asarray(target, dtype=float)
    require(len(target) >= 100, f"Series too short: {path}")
    if not np.isfinite(target).all():
        target = (
            pd.Series(target)
            .replace([np.inf, -np.inf], np.nan)
            .interpolate(limit_direction="both")
            .to_numpy(float)
        )
    require(np.isfinite(target).all(), f"Non-finite values remain: {path}")
    return target


def lag_design(values: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    require(len(values) > order + 10, "Insufficient values for AR fit")
    rows = len(values) - order
    design = np.ones((rows, order + 1), dtype=float)
    for lag in range(1, order + 1):
        design[:, lag] = values[order - lag : len(values) - lag]
    return design, values[order:]


@dataclass(frozen=True)
class ARModel:
    location: float
    input_scale: float
    residual_scale: float
    coefficients: list[float]
    order: int


def fit_ar(values: np.ndarray, order: int, ridge: float) -> ARModel:
    location = float(np.mean(values))
    input_scale = float(np.std(values, ddof=1))
    require(np.isfinite(input_scale) and input_scale > 1e-10, "Degenerate training channel")
    z = (values - location) / input_scale
    design, target = lag_design(z, order)
    penalty = np.eye(design.shape[1]) * float(ridge)
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    residual = target - design @ coefficients
    residual_scale = float(np.std(residual, ddof=1))
    require(
        np.isfinite(residual_scale) and residual_scale > 1e-10,
        "Degenerate AR residual scale",
    )
    return ARModel(
        location=location,
        input_scale=input_scale,
        residual_scale=residual_scale,
        coefficients=coefficients.tolist(),
        order=int(order),
    )


def innovation_scores(values: np.ndarray, model: ARModel) -> np.ndarray:
    z = (values - model.location) / model.input_scale
    design, target = lag_design(z, model.order)
    prediction = design @ np.asarray(model.coefficients, dtype=float)
    score = np.full(len(values), np.nan, dtype=float)
    score[model.order :] = np.abs(target - prediction) / model.residual_scale
    return score


def test_innovation_scores(
    train: np.ndarray, test: np.ndarray, model: ARModel
) -> np.ndarray:
    joined = np.concatenate([train[-model.order :], test])
    joined_scores = innovation_scores(joined, model)
    return joined_scores[model.order :]


def trailing_max(values: np.ndarray, width: int) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=float)
    for index in range(width - 1, len(values)):
        chunk = values[index - width + 1 : index + 1]
        if np.isfinite(chunk).all():
            result[index] = float(np.max(chunk))
    return result


def trailing_any(values: np.ndarray, width: int) -> np.ndarray:
    values = np.asarray(values, dtype=bool)
    cumulative = np.concatenate([[0], np.cumsum(values.astype(int))])
    result = np.ones(len(values), dtype=bool)
    for index in range(width - 1, len(values)):
        result[index] = (
            cumulative[index + 1] - cumulative[index - width + 1]
        ) > 0
    return result


def anomaly_mask(length: int, intervals: Iterable[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    for start, end in intervals:
        if start >= length:
            continue
        mask[max(start, 0) : min(end + 1, length)] = True
    return mask


def score_channel(
    root: Path,
    row: pd.Series,
    order: int,
    ridge: float,
    overlap_width: int,
) -> tuple[pd.DataFrame, dict[str, object], list[dict[str, object]]]:
    channel = str(row.channel_id)
    train_path = root / "data" / "train" / f"{channel}.npy"
    test_path = root / "data" / "test" / f"{channel}.npy"
    train = load_target(train_path)
    test = load_target(test_path)

    model_end = max(order + 30, int(math.floor(0.40 * len(train))))
    threshold_end = max(model_end + 20, int(math.floor(0.70 * len(train))))
    require(threshold_end < len(train) - 20, f"No calibration tail: {channel}")
    model = fit_ar(train[:model_end], order, ridge)
    train_score = innovation_scores(train, model)
    test_score = test_innovation_scores(train, test, model)
    train_overlap = trailing_max(train_score, overlap_width)
    test_overlap = trailing_max(test_score, overlap_width)

    point_anomaly = anomaly_mask(len(test), row.anomaly_sequences)
    overlap_anomaly = trailing_any(point_anomaly, overlap_width)
    records: list[dict[str, object]] = []

    def append_phase(
        role: str,
        phase: str,
        steps: np.ndarray,
        base: np.ndarray,
        overlap: np.ndarray,
        contaminated: np.ndarray,
    ) -> None:
        for step, raw, rolling, bad in zip(steps, base, overlap, contaminated):
            if bad or not (np.isfinite(raw) and np.isfinite(rolling)):
                continue
            records.append(
                {
                    "dataset": str(row.spacecraft),
                    "channel_id": channel,
                    "split_role": role,
                    "phase": phase,
                    "step": int(step),
                    "abs_ar_innovation": float(raw),
                    f"rolling_max_{overlap_width}": float(rolling),
                    "label": 0,
                }
            )

    append_phase(
        "nominal_fit",
        "train",
        np.arange(model_end, threshold_end),
        train_score[model_end:threshold_end],
        train_overlap[model_end:threshold_end],
        np.zeros(threshold_end - model_end, dtype=bool),
    )
    append_phase(
        "nominal_calibration",
        "train",
        np.arange(threshold_end, len(train)),
        train_score[threshold_end:],
        train_overlap[threshold_end:],
        np.zeros(len(train) - threshold_end, dtype=bool),
    )
    append_phase(
        "nominal_test",
        "test",
        np.arange(len(test)),
        test_score,
        test_overlap,
        overlap_anomaly,
    )

    info = {
        "dataset": str(row.spacecraft),
        "channel_id": channel,
        "train_points": int(len(train)),
        "test_points": int(len(test)),
        "labelled_anomaly_points": int(point_anomaly.sum()),
        "excluded_contaminated_test_points": int(overlap_anomaly.sum()),
        "source_metadata_rows": int(row.source_rows),
        "model_fit_end": int(model_end),
        "threshold_fit_end": int(threshold_end),
        "input_scale": model.input_scale,
        "residual_scale": model.residual_scale,
    }
    hashes = [
        {"path": str(train_path), "sha256": sha256(train_path)},
        {"path": str(test_path), "sha256": sha256(test_path)},
    ]
    return pd.DataFrame(records), info, hashes


def cp_interval(k: int, n: int, confidence: float) -> tuple[float, float]:
    require(0 <= k <= n and n > 0, "Invalid binomial count")
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lower, upper


def acf_values(values: np.ndarray, max_lag: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) < 3 or np.var(values) <= 0:
        return np.full(min(max_lag, max(0, len(values) - 1)), np.nan)
    centered = values - values.mean()
    denominator = float(centered @ centered)
    lags = min(max_lag, len(values) - 1)
    return np.asarray(
        [float(centered[:-lag] @ centered[lag:] / denominator) for lag in range(1, lags + 1)]
    )


def ljung_box(values: np.ndarray, max_lag: int) -> tuple[float, float, float]:
    acf = acf_values(values, max_lag)
    finite = np.isfinite(acf)
    if not finite.any():
        return float("nan"), float("nan"), float("nan")
    lags = np.arange(1, len(acf) + 1)[finite]
    n = len(values)
    statistic = float(n * (n + 2) * np.sum(acf[finite] ** 2 / np.maximum(n - lags, 1)))
    return float(acf[0]), statistic, float(chi2.sf(statistic, len(lags)))


def fisher_combine(pvalues: Iterable[float]) -> tuple[float, float]:
    values = np.asarray(
        [p for p in pvalues if np.isfinite(p) and 0 <= p <= 1], dtype=float
    )
    if len(values) == 0:
        return float("nan"), float("nan")
    # scipy survival functions legitimately underflow to 0 for overwhelming
    # evidence. Dropping those values would perversely erase the strongest
    # dependence signals from Fisher's combination.
    values = np.maximum(values, np.finfo(float).tiny)
    statistic = float(-2 * np.log(values).sum())
    return statistic, float(chi2.sf(statistic, 2 * len(values)))


def cluster_effective_n(frame: pd.DataFrame) -> float:
    values = frame["exceedance"].to_numpy(float)
    n = len(values)
    groups = int(frame["channel_id"].nunique())
    p = float(values.mean())
    if n < 2 or groups < 2 or not (0 < p < 1):
        return float("nan")
    centered_sums = (
        frame.assign(centered=frame["exceedance"].astype(float) - p)
        .groupby("channel_id")["centered"]
        .sum()
        .to_numpy(float)
    )
    variance_mean = groups / (groups - 1.0) * float(centered_sums @ centered_sums) / (n * n)
    if variance_mean <= 0:
        return float("nan")
    return float(min(max(p * (1 - p) / variance_mean, 1.0), n))


def contiguous_segments(group: pd.DataFrame) -> list[np.ndarray]:
    ordered = group.sort_values(["phase", "step"], kind="mergesort")
    result = []
    for _, phase in ordered.groupby("phase", sort=False):
        steps = phase["step"].to_numpy(int)
        values = phase["exceedance"].to_numpy(int)
        starts = np.concatenate([[0], np.flatnonzero(np.diff(steps) != 1) + 1])
        ends = np.concatenate([starts[1:], [len(steps)]])
        result.extend(values[a:b] for a, b in zip(starts, ends) if b - a >= 10)
    return result


def whole_series_bootstrap(
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    replicates: int,
    seed: int,
    confidence: float,
    lower_target: float,
    upper_target: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    cal = calibration.groupby("channel_id")["exceedance"].agg(["sum", "count"])
    tst = test.groupby("channel_id")["exceedance"].agg(["sum", "count"])
    shared = cal.index.intersection(tst.index)
    require(len(shared) >= 5, "Too few shared telemetry channels")
    require(len(shared) == len(cal) == len(tst), "Calibration/test channel mismatch")
    cal = cal.loc[shared]
    tst = tst.loc[shared]
    cs, cn = cal["sum"].to_numpy(int), cal["count"].to_numpy(int)
    ts, tn = tst["sum"].to_numpy(int), tst["count"].to_numpy(int)
    rng = np.random.default_rng(seed)
    rows = []
    batch = 500
    for start in range(0, replicates, batch):
        size = min(batch, replicates - start)
        chosen = rng.integers(0, len(shared), size=(size, len(shared)))
        kc = cs[chosen].sum(axis=1)
        nc = cn[chosen].sum(axis=1)
        kt = ts[chosen].sum(axis=1)
        nt = tn[chosen].sum(axis=1)
        for offset in range(size):
            lo, hi = cp_interval(int(kc[offset]), int(nc[offset]), confidence)
            cal_certified = lo >= lower_target and hi <= upper_target
            test_rate = float(kt[offset] / nt[offset])
            rows.append(
                {
                    "replicate": start + offset,
                    "calibration_rate": float(kc[offset] / nc[offset]),
                    "test_rate": test_rate,
                    "naive_calibration_certified": bool(cal_certified),
                    "naive_false_pass": bool(
                        cal_certified and not (lower_target <= test_rate <= upper_target)
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    tail = (1.0 - confidence) / 2.0
    summary = {
        "bootstrap_scheme": "paired_whole_telemetry_channel",
        "bootstrap_channels": int(len(shared)),
        "calibration_cluster_lower": float(frame.calibration_rate.quantile(tail)),
        "calibration_cluster_upper": float(frame.calibration_rate.quantile(1 - tail)),
        "test_cluster_lower": float(frame.test_rate.quantile(tail)),
        "test_cluster_upper": float(frame.test_rate.quantile(1 - tail)),
        "bootstrap_naive_false_pass_frequency": float(frame.naive_false_pass.mean()),
        "calibration_cluster_sd": float(frame.calibration_rate.std(ddof=1)),
        "test_cluster_sd": float(frame.test_rate.std(ddof=1)),
    }
    return summary, frame


def analyse_score(
    frame: pd.DataFrame,
    dataset: str,
    score_column: str,
    alpha: float,
    confidence: float,
    lower_target: float,
    upper_target: float,
    replicates: int,
    seed: int,
    max_lag: int,
    minimum_exact_units: int,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    subset = frame[frame.dataset == dataset].copy()
    fit = subset[subset.split_role == "nominal_fit"].copy()
    calibration = subset[subset.split_role == "nominal_calibration"].copy()
    test = subset[subset.split_role == "nominal_test"].copy()
    channels = set(fit.channel_id) & set(calibration.channel_id) & set(test.channel_id)
    require(len(channels) >= 5, f"{dataset}: too few complete channels")
    fit, calibration, test = [x[x.channel_id.isin(channels)].copy() for x in (fit, calibration, test)]
    threshold = float(np.quantile(fit[score_column], 1 - alpha, method="higher"))
    for part in (calibration, test):
        part["exceedance"] = (part[score_column] > threshold).astype(int)

    kc, nc = int(calibration.exceedance.sum()), len(calibration)
    kt, nt = int(test.exceedance.sum()), len(test)
    cal_lo, cal_hi = cp_interval(kc, nc, confidence)
    test_lo, test_hi = cp_interval(kt, nt, confidence)
    naive_certified = cal_lo >= lower_target and cal_hi <= upper_target

    dependence_rows = []
    pvalues = []
    for role_name, part in (("calibration", calibration), ("test", test)):
        for channel, group in part.groupby("channel_id", sort=True):
            segments = contiguous_segments(group)
            for segment_index, values in enumerate(segments):
                lag1, statistic, pvalue = ljung_box(values, max_lag)
                if np.isfinite(pvalue):
                    pvalues.append(pvalue)
                dependence_rows.append(
                    {
                        "dataset": dataset,
                        "score": score_column,
                        "role": role_name,
                        "channel_id": channel,
                        "segment": segment_index,
                        "windows": len(values),
                        "lag1_autocorrelation": lag1,
                        "ljung_box_q": statistic,
                        "ljung_box_p": pvalue,
                    }
                )
    _, dependence_p = fisher_combine(pvalues)
    neff_cal = cluster_effective_n(calibration)
    neff_test = cluster_effective_n(test)
    bootstrap_summary, bootstrap = whole_series_bootstrap(
        calibration,
        test,
        replicates,
        seed,
        confidence,
        lower_target,
        upper_target,
    )
    test_rate = kt / nt
    cluster_calibration_certified = (
        bootstrap_summary["calibration_cluster_lower"] >= lower_target
        and bootstrap_summary["calibration_cluster_upper"] <= upper_target
    )
    heldout_violation = not (lower_target <= test_rate <= upper_target)
    heldout_cluster_confirmed = (
        bootstrap_summary["test_cluster_upper"] < lower_target
        or bootstrap_summary["test_cluster_lower"] > upper_target
    )
    result = {
        "dataset": dataset,
        "score": score_column,
        "threshold": threshold,
        "threshold_source": "nominal_fit_empirical_higher_quantile",
        "fit_windows": int(len(fit)),
        "calibration_windows": int(nc),
        "test_windows": int(nt),
        "telemetry_channels": int(len(channels)),
        "minimum_exact_independent_units": int(minimum_exact_units),
        "independent_unit_shortfall": int(max(0, minimum_exact_units - len(channels))),
        "window_count_meets_minimum": bool(nc >= minimum_exact_units),
        "channel_count_meets_minimum": bool(len(channels) >= minimum_exact_units),
        "calibration_exceedances": kc,
        "calibration_rate": kc / nc,
        "naive_window_lower": cal_lo,
        "naive_window_upper": cal_hi,
        "naive_window_certified": bool(naive_certified),
        "test_exceedances": kt,
        "test_rate": test_rate,
        "test_naive_lower": test_lo,
        "test_naive_upper": test_hi,
        "cluster_effective_n_calibration": neff_cal,
        "cluster_effective_n_test": neff_test,
        "calibration_design_effect": float(nc / neff_cal),
        "test_design_effect": float(nt / neff_test),
        "combined_window_dependence_p": dependence_p,
        "cluster_calibration_diagnostic_pass": bool(cluster_calibration_certified),
        "heldout_target_violation": bool(heldout_violation),
        "heldout_cluster_confirmed_violation": bool(heldout_cluster_confirmed),
        "naive_false_pass": bool(naive_certified and heldout_violation),
        "naive_cluster_confirmed_false_pass": bool(
            naive_certified and heldout_cluster_confirmed
        ),
        **bootstrap_summary,
        "evidence_status": "POSTHOC_REAL_BENCHMARK_DIAGNOSTIC",
    }
    bootstrap.insert(0, "score", score_column)
    bootstrap.insert(0, "dataset", dataset)
    return result, pd.DataFrame(dependence_rows), bootstrap


def make_figures(
    summary: pd.DataFrame,
    output: Path,
    lower_target: float,
    upper_target: float,
) -> None:
    labels = [f"{row.dataset}\n{row.score}" for row in summary.itertuples()]
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(max(9, 2.2 * len(summary)), 5.5))
    ax.axhspan(lower_target, upper_target, color="#d8eed8", alpha=0.7, label="target band")
    ax.errorbar(
        x - 0.08,
        summary.calibration_rate,
        yerr=[
            summary.calibration_rate - summary.calibration_cluster_lower,
            summary.calibration_cluster_upper - summary.calibration_rate,
        ],
        fmt="o",
        capsize=4,
        label="calibration, channel bootstrap",
    )
    ax.errorbar(
        x + 0.08,
        summary.test_rate,
        yerr=[
            summary.test_rate - summary.test_cluster_lower,
            summary.test_cluster_upper - summary.test_rate,
        ],
        fmt="s",
        capsize=4,
        label="held-out nominal test, channel bootstrap",
    )
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("exceedance rate")
    ax.set_title("NASA telemetry: cluster-aware validity audit")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "cluster_validity_rates.png", dpi=200)
    fig.savefig(output / "cluster_validity_rates.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(9, 2.2 * len(summary)), 5.5))
    width = 0.25
    ax.bar(x - width, summary.calibration_windows, width, label="raw calibration windows")
    ax.bar(x, summary.cluster_effective_n_calibration, width, label="variance-equivalent windows")
    ax.bar(x + width, summary.telemetry_channels, width, label="whole telemetry channels")
    ax.axhline(
        float(summary.minimum_exact_independent_units.iloc[0]),
        color="black",
        linestyle="--",
        label="99% exact-gate requirement",
    )
    ax.set_yscale("log")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("count (log scale)")
    ax.set_title("Raw windows are not independent experimental units")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "window_information_inflation.png", dpi=200)
    fig.savefig(output / "window_information_inflation.pdf")
    plt.close(fig)


def write_evidence(summary: pd.DataFrame, output: Path) -> None:
    rows = []
    for row in summary.itertuples():
        rows.append(
            f"| {row.dataset} | `{row.score}` | {row.telemetry_channels} | "
            f"{row.calibration_windows} | {row.cluster_effective_n_calibration:.1f} | "
            f"{row.calibration_design_effect:.2f} | {row.combined_window_dependence_p:.3g} | "
            f"{row.naive_window_certified} | {row.naive_false_pass} |"
        )
    any_dependence = bool((summary.combined_window_dependence_p < 0.05).any())
    any_false_pass = bool(summary.naive_false_pass.any())
    all_short = bool((~summary.channel_count_meets_minimum).all())
    text = f"""# NASA SMAP/MSL window-unit audit

Status: **POST-HOC REAL-BENCHMARK DIAGNOSTIC**

This audit fits each channel's AR model only on its early nominal training
history. The population threshold uses a later nominal-fit segment; the
equivalence gate uses a still-later nominal-calibration segment. Expert labels
are used only to remove anomaly-contaminated test windows before evaluating
nominal held-out validity.

| benchmark | score | channels | calibration windows | variance-equivalent windows | design effect | combined dependence p | naive certified | naive false pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
{chr(10).join(rows)}

## Defensible conclusions

- Detected serial dependence in at least one score: **{any_dependence}**.
- A naive window-level false pass occurred: **{any_false_pass}**.
- Every benchmark cell has fewer independent telemetry channels than the
  predeclared exact-gate requirement: **{all_short}**.
- Raw window counts and estimated variance-equivalent counts are diagnostics;
  neither is an exact number of independent Bernoulli trials.
- The near-minimax impossibility statement applies distribution-free when a
  whole telemetry channel is the independent unit, or in a worst-case model
  allowing arbitrary dependence within channels. It is not a theorem that no
  dependence model can extract information from repeated windows.

## Prohibited claims

- Do not say that every window-level analysis is invalid.
- Do not replace the independent-unit count by an estimated effective sample
  size inside the exact binomial theorem.
- Do not call this post-hoc diagnostic a prospective confirmation.
"""
    (output / "EVIDENCE.md").write_text(text, encoding="utf-8")


def write_checksums(output: Path) -> None:
    targets = sorted(
        path for path in output.iterdir() if path.is_file() and path.name != "SHA256SUMS.txt"
    )
    (output / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in targets),
        encoding="utf-8",
    )


def run_campaign(args: argparse.Namespace) -> None:
    root = ensure_source(Path(args.telemanom_root), args.download)
    output = Path(args.output)
    require(not output.exists() or not any(output.iterdir()), f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    metadata = load_channel_metadata(root)
    requested = {value.upper() for value in args.spacecraft}
    metadata = metadata[metadata.spacecraft.isin(requested)].copy()
    require(len(metadata) > 0, "No requested spacecraft channels")

    score_frames = []
    channel_rows = []
    hash_rows = [
        {
            "path": str(root / "labeled_anomalies.csv"),
            "sha256": sha256(root / "labeled_anomalies.csv"),
        }
    ]
    for index, row in enumerate(metadata.itertuples(index=False), start=1):
        print(f"SCORE {index}/{len(metadata)} {row.spacecraft} {row.channel_id}", flush=True)
        frame, info, hashes = score_channel(
            root,
            pd.Series(row._asdict()),
            args.ar_order,
            args.ridge,
            args.overlap_width,
        )
        score_frames.append(frame)
        channel_rows.append(info)
        hash_rows.extend(hashes)
    scores = pd.concat(score_frames, ignore_index=True)
    channel_inventory = pd.DataFrame(channel_rows)
    input_hashes = pd.DataFrame(hash_rows).drop_duplicates("path").sort_values("path")
    scores.to_csv(output / "window_scores.csv", index=False)
    channel_inventory.to_csv(output / "channel_inventory.csv", index=False)
    input_hashes.to_csv(output / "input_hashes.csv", index=False)

    summary_rows = []
    dependence_frames = []
    bootstrap_frames = []
    score_columns = ["abs_ar_innovation", f"rolling_max_{args.overlap_width}"]
    for dataset_index, dataset in enumerate(sorted(scores.dataset.unique())):
        for score_index, score in enumerate(score_columns):
            print(f"AUDIT {dataset} {score}", flush=True)
            result, dependence, bootstrap = analyse_score(
                scores,
                dataset,
                score,
                args.alpha,
                args.confidence,
                args.lower_target,
                args.upper_target,
                args.bootstrap,
                args.seed + 1009 * dataset_index + 97 * score_index,
                args.max_lag,
                args.minimum_exact_units,
            )
            summary_rows.append(result)
            dependence_frames.append(dependence)
            bootstrap_frames.append(bootstrap)
    summary = pd.DataFrame(summary_rows)
    dependence = pd.concat(dependence_frames, ignore_index=True)
    bootstrap = pd.concat(bootstrap_frames, ignore_index=True)
    summary.to_csv(output / "dataset_summary.csv", index=False)
    dependence.to_csv(output / "series_dependence.csv", index=False)
    bootstrap.to_csv(output / "bootstrap_replicates.csv", index=False)

    protocol = {
        "status": "POSTHOC_REAL_BENCHMARK_DIAGNOSTIC",
        "created_at_utc": utc_now(),
        "source_repository": SOURCE_REPOSITORY,
        "source_paper": SOURCE_PAPER,
        "source_commit": repository_commit(root),
        "independent_resampling_unit": "whole telemetry channel",
        "naive_comparator_unit": "time-point/window exceedance",
        "threshold_source": "nominal_fit only",
        "calibration_source": "later nominal training segment",
        "test_source": "expert-label-filtered nominal test points",
        "alternative_test_points_used": False,
        "labels_used": "only to exclude anomaly-contaminated test windows",
        "ar_order": args.ar_order,
        "ridge": args.ridge,
        "overlap_width": args.overlap_width,
        "alpha": args.alpha,
        "confidence": args.confidence,
        "target_interval": [args.lower_target, args.upper_target],
        "bootstrap_replicates": args.bootstrap,
        "minimum_exact_independent_units": args.minimum_exact_units,
        "seed": args.seed,
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    make_figures(summary, output, args.lower_target, args.upper_target)
    write_evidence(summary, output)
    manifest = {
        "status": "PASS",
        "created_at_utc": utc_now(),
        "datasets": sorted(scores.dataset.unique().tolist()),
        "channels": int(scores.channel_id.nunique()),
        "score_rows": int(len(scores)),
        "audit_cells": int(len(summary)),
        "naive_false_pass_cells": int(summary.naive_false_pass.sum()),
        "dependence_detected_cells": int((summary.combined_window_dependence_p < 0.05).sum()),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    write_checksums(output)

    display = [
        "dataset",
        "score",
        "telemetry_channels",
        "calibration_windows",
        "test_windows",
        "calibration_rate",
        "test_rate",
        "calibration_design_effect",
        "test_design_effect",
        "combined_window_dependence_p",
        "naive_window_certified",
        "cluster_calibration_diagnostic_pass",
        "naive_false_pass",
        "naive_cluster_confirmed_false_pass",
        "channel_count_meets_minimum",
    ]
    print("\n=== NASA WINDOW-UNIT AUDIT ===")
    print(summary[display].to_string(index=False))
    print("\nFINAL NASA WINDOW-DEPENDENCE STATUS: PASS")


def create_selftest_source(root: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    (root / "data" / "train").mkdir(parents=True)
    (root / "data" / "test").mkdir(parents=True)
    metadata_rows = []
    for spacecraft, count in (("SMAP", 10), ("MSL", 8)):
        for index in range(count):
            channel = f"{spacecraft[0]}-{index + 1}"
            train = np.zeros(700)
            test = np.zeros(550)
            phi = 0.55 + 0.25 * rng.random()
            for t in range(1, len(train)):
                train[t] = phi * train[t - 1] + rng.normal()
            for t in range(1, len(test)):
                test[t] = phi * test[t - 1] + 1.20 * rng.normal()
            test[300:320] += 5.0
            np.save(root / "data" / "train" / f"{channel}.npy", train[:, None])
            np.save(root / "data" / "test" / f"{channel}.npy", test[:, None])
            metadata_rows.append(
                {
                    "chan_id": channel,
                    "spacecraft": spacecraft,
                    "anomaly_sequences": "[[300, 319]]",
                    "class": "[point]",
                    "num_values": len(test),
                }
            )
    pd.DataFrame(metadata_rows).to_csv(root / "labeled_anomalies.csv", index=False)


def run_selftest(args: argparse.Namespace) -> None:
    output = Path(args.output)
    if output.exists():
        shutil.rmtree(output)
    with tempfile.TemporaryDirectory(prefix="nasa-window-selftest-") as temporary:
        root = Path(temporary) / "telemanom"
        create_selftest_source(root, args.seed)
        args.telemanom_root = str(root)
        args.download = False
        args.bootstrap = min(args.bootstrap, 300)
        run_campaign(args)
    summary = pd.read_csv(output / "dataset_summary.csv")
    require(len(summary) == 4, "Self-test did not produce four audit cells")
    require(summary.naive_window_certified.notna().all(), "Missing self-test decisions")
    print("FINAL NASA WINDOW CAMPAIGN SELFTEST: PASS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--telemanom-root", default="external/telemanom")
    parser.add_argument("--output", default="outputs/nasa_window_dependence_audit_v1")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--spacecraft", nargs="+", default=["SMAP", "MSL"])
    parser.add_argument("--ar-order", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--overlap-width", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--lower-target", type=float, default=0.025)
    parser.add_argument("--upper-target", type=float, default=0.075)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--max-lag", type=int, default=50)
    parser.add_argument("--minimum-exact-units", type=int, default=943)
    parser.add_argument("--seed", type=int, default=20260918)
    args = parser.parse_args()
    require(0 < args.alpha < 1, "alpha must be in (0,1)")
    require(0 < args.lower_target < args.upper_target < 1, "Invalid target interval")
    require(0 < args.confidence < 1, "confidence must be in (0,1)")
    require(args.bootstrap >= 100, "Use at least 100 bootstrap replicates")
    require(args.ar_order >= 1, "AR order must be positive")
    require(args.overlap_width >= 2, "Overlap width must be at least two")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.self_test:
        run_selftest(arguments)
    else:
        run_campaign(arguments)
