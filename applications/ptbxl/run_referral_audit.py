#!/usr/bin/env python3
"""Frozen PTB-XL selective-referral audit with patient-disjoint splits."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import wfdb
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact_iid_audit(total: int, events: int, p_lower: float,
                    p_upper: float, alpha: float) -> dict:
    lower_p = float(binom.sf(events - 1, total, p_lower))
    upper_p = float(binom.cdf(events, total, p_upper))
    grid = np.arange(total + 1)
    accepted = grid[
        (binom.sf(grid - 1, total, p_lower) <= alpha)
        & (binom.cdf(grid, total, p_upper) <= alpha)
    ]
    gate = None if not len(accepted) else [int(accepted[0]), int(accepted[-1])]
    return {
        "total": int(total),
        "events": int(events),
        "rate": float(events / total),
        "lower_boundary_p": lower_p,
        "upper_boundary_p": upper_p,
        "gate": gate,
        "certified": bool(lower_p <= alpha and upper_p <= alpha),
    }


def window_features(signal: np.ndarray, windows: int) -> np.ndarray:
    signal = np.nan_to_num(np.asarray(signal, dtype=np.float32))
    usable = (signal.shape[0] // windows) * windows
    if usable == 0:
        raise ValueError("recording is shorter than the requested window count")
    signal = signal[:usable]
    width = usable // windows
    rows = []
    for index in range(windows):
        segment = signal[index * width:(index + 1) * width]
        difference = np.diff(segment, axis=0)
        statistics = [
            segment.mean(axis=0),
            segment.std(axis=0),
            np.sqrt(np.mean(segment * segment, axis=0)),
            segment.min(axis=0),
            segment.max(axis=0),
            np.mean(np.abs(difference), axis=0),
            np.quantile(segment, 0.25, axis=0),
            np.quantile(segment, 0.75, axis=0),
        ]
        rows.append(np.concatenate(statistics).astype(np.float32))
    return np.stack(rows)


def prepare_design(data_root: Path) -> pd.DataFrame:
    metadata = pd.read_csv(data_root / "ptbxl_database.csv")
    statements = pd.read_csv(data_root / "scp_statements.csv", index_col=0)
    diagnostic = set(
        statements.index[
            statements["diagnostic"].fillna(0).astype(float).eq(1.0)
        ].astype(str)
    )

    def label_codes(text: str) -> tuple[int, int]:
        codes = set(ast.literal_eval(text)) & diagnostic
        abnormal = bool(codes - {"NORM"})
        normal = "NORM" in codes
        return int(normal or abnormal), int(abnormal)

    parsed = metadata["scp_codes"].map(label_codes)
    metadata["eligible"] = parsed.map(lambda item: item[0])
    metadata["label"] = parsed.map(lambda item: item[1])
    design = (
        metadata.loc[metadata["eligible"].eq(1)]
        .sort_values("ecg_id")
        .drop_duplicates("patient_id", keep="first")
        .copy()
    )
    train = set(design.loc[design.strat_fold <= 8, "patient_id"])
    calibration = set(design.loc[design.strat_fold == 9, "patient_id"])
    test = set(design.loc[design.strat_fold == 10, "patient_id"])
    if train & calibration or train & test or calibration & test:
        raise RuntimeError("patient leakage across folds")
    return design


def extract_cache(design: pd.DataFrame, data_root: Path, cache: Path,
                  windows: int, jobs: int) -> dict[str, np.ndarray]:
    records = list(design[[
        "patient_id", "ecg_id", "strat_fold", "filename_lr", "label"
    ]].itertuples(index=False, name=None))

    def extract(record):
        patient, ecg, fold, filename, label = record
        signal, _ = wfdb.rdsamp(str(data_root / filename))
        features = window_features(signal, windows)
        return patient, ecg, fold, label, features

    feature_rows = []
    patient_rows = []
    ecg_rows = []
    fold_rows = []
    label_rows = []
    window_rows = []
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        for number, result in enumerate(executor.map(extract, records), start=1):
            patient, ecg, fold, label, features = result
            feature_rows.append(features)
            patient_rows.extend([patient] * windows)
            ecg_rows.extend([ecg] * windows)
            fold_rows.extend([fold] * windows)
            label_rows.extend([label] * windows)
            window_rows.extend(range(windows))
            if number % 250 == 0 or number == len(records):
                print(f"features: {number}/{len(records)} patients", flush=True)

    arrays = {
        "X": np.concatenate(feature_rows).astype(np.float32),
        "patient_id": np.asarray(patient_rows),
        "ecg_id": np.asarray(ecg_rows),
        "fold": np.asarray(fold_rows, dtype=np.int16),
        "label": np.asarray(label_rows, dtype=np.int8),
        "window": np.asarray(window_rows, dtype=np.int8),
    }
    np.savez_compressed(cache, **arrays)
    return arrays


def load_or_extract(design: pd.DataFrame, data_root: Path, cache: Path,
                    windows: int, jobs: int) -> dict[str, np.ndarray]:
    if cache.exists():
        print(f"loading cache: {cache}", flush=True)
        with np.load(cache) as stored:
            arrays = {key: stored[key] for key in stored.files}
        if arrays["window"].max() + 1 != windows:
            raise RuntimeError("cache window count does not match --windows")
        return arrays
    return extract_cache(design, data_root, cache, windows, jobs)


def referral_cutoff(scores: np.ndarray, target_rate: float) -> float:
    ordered = np.sort(np.asarray(scores, dtype=float))
    count = max(1, int(round(target_rate * len(ordered))))
    lower = ordered[-count - 1]
    upper = ordered[-count]
    if lower < upper:
        return float((lower + upper) / 2.0)
    return float(np.nextafter(upper, np.inf))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--windows", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=32)
    parser.add_argument("--target-rate", type=float, default=0.05)
    parser.add_argument("--p-lower", type=float, default=0.025)
    parser.add_argument("--p-upper", type=float, default=0.075)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20260922)
    args = parser.parse_args()

    np.random.seed(args.seed)
    data_root = Path(args.data_root).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = output / f"window_features_m{args.windows}.npz"

    design = prepare_design(data_root)
    design.to_csv(output / "frozen_patient_design.csv", index=False)
    arrays = load_or_extract(
        design, data_root, cache, args.windows, args.jobs
    )
    X = arrays["X"]
    folds = arrays["fold"]
    labels = arrays["label"]
    train = folds <= 8
    calibration = folds == 9
    test = folds == 10

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=1000,
            solver="lbfgs", random_state=args.seed,
        ),
    )
    print("fitting classifier", flush=True)
    model.fit(X[train], labels[train])
    joblib.dump(model, output / "classifier.joblib")
    probability = model.predict_proba(X)[:, 1]
    uncertainty = 1.0 - np.abs(2.0 * probability - 1.0)
    cutoff = referral_cutoff(uncertainty[calibration], args.target_rate)
    referred = uncertainty > cutoff
    prediction = probability >= 0.5

    test_results = pd.DataFrame({
        "patient_id": arrays["patient_id"][test],
        "ecg_id": arrays["ecg_id"][test],
        "window": arrays["window"][test],
        "label": labels[test],
        "probability_abnormal": probability[test],
        "uncertainty": uncertainty[test],
        "referred": referred[test].astype(int),
        "prediction": prediction[test].astype(int),
        "correct": (prediction[test] == labels[test]).astype(int),
    })
    test_results.to_csv(output / "heldout_window_results.csv", index=False)

    clusters = (
        test_results.groupby("patient_id", as_index=False)
        .agg(total=("referred", "size"), failures=("referred", "sum"))
    )
    if not clusters["total"].eq(args.windows).all():
        raise RuntimeError("test clusters do not all have the requested size")
    clusters.to_csv(output / "cluster_counts.csv", index=False)

    total = int(clusters["total"].sum())
    events = int(clusters["failures"].sum())
    rate = events / total
    m = args.windows
    pair_probability = float(
        (clusters.failures * (clusters.failures - 1)).sum()
        / (len(clusters) * m * (m - 1))
    )
    rho = float((pair_probability - rate**2) / (rate * (1.0 - rate)))
    design_effect = float(1.0 + (m - 1) * rho)

    fixed_window = (args.windows - 1) // 2
    patient_sample = test_results.loc[test_results.window.eq(fixed_window)]
    patient_total = int(len(patient_sample))
    patient_events = int(patient_sample.referred.sum())

    calibration_rate = float(referred[calibration].mean())
    window_audit = exact_iid_audit(
        total, events, args.p_lower, args.p_upper, args.alpha
    )
    patient_audit = exact_iid_audit(
        patient_total, patient_events,
        args.p_lower, args.p_upper, args.alpha,
    )
    test_patient_probability = (
        test_results.groupby("patient_id")["probability_abnormal"].mean()
    )
    test_patient_label = test_results.groupby("patient_id")["label"].first()

    summary = {
        "frozen_design": {
            "train_folds": list(range(1, 9)),
            "threshold_fold": 9,
            "heldout_fold": 10,
            "one_record_per_patient": True,
            "windows_per_patient": args.windows,
            "fixed_independent_window_index": fixed_window,
            "target_referral_rate": args.target_rate,
        },
        "sample_sizes": {
            "training_patients": int(design.strat_fold.le(8).sum()),
            "threshold_patients": int(design.strat_fold.eq(9).sum()),
            "heldout_patients": int(design.strat_fold.eq(10).sum()),
        },
        "classifier": {
            "heldout_window_accuracy": float(
                accuracy_score(labels[test], prediction[test])
            ),
            "heldout_window_auc": float(
                roc_auc_score(labels[test], probability[test])
            ),
            "heldout_patient_auc": float(
                roc_auc_score(test_patient_label, test_patient_probability)
            ),
        },
        "threshold": {
            "uncertainty_cutoff": cutoff,
            "calibration_referral_rate": calibration_rate,
        },
        "all_heldout_windows_naive_iid": window_audit,
        "dependence_diagnostic": {
            "pair_probability": pair_probability,
            "intracluster_correlation": rho,
            "design_effect": design_effect,
            "effective_sample_size": float(total / design_effect),
        },
        "one_fixed_window_per_patient": patient_audit,
        "interpretation": (
            "The all-window IID analysis is diagnostic only because windows "
            "share patients. The fixed-window analysis uses one prespecified "
            "binary outcome per held-out patient and targets the corresponding "
            "window-position operating rate."
        ),
        "input_hashes": {
            "ptbxl_database.csv": sha256(data_root / "ptbxl_database.csv"),
            "scp_statements.csv": sha256(data_root / "scp_statements.csv"),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    pd.DataFrame([
        {"case": "ptbxl_all_windows", "total": total, "observed": events},
        {
            "case": "ptbxl_one_fixed_window_per_patient",
            "total": patient_total,
            "observed": patient_events,
        },
    ]).to_csv(output / "consistency_cases.csv", index=False)

    position_cases = (
        test_results.groupby("window", as_index=False)
        .agg(total=("referred", "size"), observed=("referred", "sum"))
        .rename(columns={"window": "position"})
    )
    position_cases.insert(
        0,
        "case",
        position_cases["position"].map(
            lambda value: f"ptbxl_fixed_window_{int(value)}"
        ),
    )
    position_cases.to_csv(output / "window_position_cases.csv", index=False)

    print(json.dumps(summary, indent=2), flush=True)
    print(f"Wrote: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
