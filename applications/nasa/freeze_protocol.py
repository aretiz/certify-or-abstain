#!/usr/bin/env python3
"""Freeze the NASA window-unit audit before telemetry arrays are opened."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit(root: Path) -> str | None:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runner",
        type=Path,
        default=Path("scripts/run_nasa_window_dependence_campaign.py"),
    )
    parser.add_argument(
        "--telemanom-root",
        type=Path,
        default=Path("external/telemanom"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/nasa_window_protocol_frozen_v1"),
    )
    args = parser.parse_args()

    metadata = args.telemanom_root / "labeled_anomalies.csv"
    require(args.runner.is_file(), f"Missing runner: {args.runner}")
    require(metadata.is_file(), f"Missing public metadata: {metadata}")
    arrays = sorted(args.telemanom_root.glob("data/**/*.npy"))
    require(
        len(arrays) == 0,
        "Telemetry arrays already exist. This protocol can no longer be "
        "described as frozen before array download.",
    )
    require(
        not args.out.exists() or not any(args.out.iterdir()),
        f"Freeze directory is not empty: {args.out}",
    )
    args.out.mkdir(parents=True, exist_ok=True)

    protocol = {
        "status": "FROZEN_BEFORE_TELEMETRY_ARRAY_DOWNLOAD",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "outcome_scores_seen_before_freeze": False,
        "telemetry_arrays_present_at_freeze": 0,
        "public_metadata_seen_before_freeze": True,
        "source_repository": "https://github.com/khundman/telemanom",
        "source_dataset": (
            "patrickfleith/nasa-anomaly-detection-dataset-smap-msl"
        ),
        "source_commit": git_commit(args.telemanom_root),
        "runner": str(args.runner),
        "runner_sha256": sha256(args.runner),
        "metadata": str(metadata),
        "metadata_sha256": sha256(metadata),
        "fixed_parameters": {
            "spacecraft": ["SMAP", "MSL"],
            "ar_order": 8,
            "ridge": 0.0001,
            "overlap_width": 8,
            "alpha": 0.05,
            "confidence": 0.99,
            "validity_interval": [0.025, 0.075],
            "bootstrap_replicates": 5000,
            "maximum_lag": 50,
            "minimum_exact_independent_units": 943,
            "seed": 20260918,
        },
        "independent_resampling_unit": "whole telemetry channel",
        "threshold_data": "middle nominal training segment only",
        "gate_data": "later nominal training segment only",
        "heldout_data": (
            "expert-label-filtered nominal test points; labels used only for "
            "exclusion"
        ),
        "primary_cell": {
            "dataset": "SMAP",
            "score": "rolling_max_8",
            "primary_endpoint": "naive_cluster_confirmed_false_pass",
        },
        "key_secondary_endpoints": [
            "combined_window_dependence_p < 0.05",
            "calibration_design_effect > 1",
            "naive_window_certified",
            "naive_false_pass",
            "channel_count_meets_minimum",
        ],
        "multiplicity": (
            "Only the named SMAP rolling_max_8 false-pass endpoint is "
            "primary. All other cells/endpoints are secondary."
        ),
        "claim_scope": (
            "Outcome-blind locked real-benchmark diagnostic. Not a fresh "
            "confirmatory power decomposition and not proof that every "
            "dependence-aware window method is invalid."
        ),
    }
    protocol_path = args.out / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    (args.out / "FROZEN_SHA256SUMS.txt").write_text(
        f"{sha256(protocol_path)}  protocol.json\n",
        encoding="utf-8",
    )
    print(json.dumps(protocol, indent=2))
    print("FINAL NASA OUTCOME-BLIND FREEZE STATUS: PASS")


if __name__ == "__main__":
    main()
