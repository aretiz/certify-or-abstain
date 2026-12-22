#!/usr/bin/env python3
"""Finite-sample empirical-Bernstein baseline for independent clusters.

Each cluster contributes its rate X_g in [0,1].  The one-sided bound is
Theorem 11 of Maurer and Pontil (2009):

  E(mean X_g) <= mean(X_g)
      + sqrt(2 S^2 log(2/delta) / G)
      + 7 log(2/delta) / (3(G-1)).

Applying the same result to 1-X_g gives the lower bound.  Using delta=alpha
on each side yields a level-alpha equivalence test by intersection-union
logic.  The displayed two-sided interval has coverage at least 1-2*alpha.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm


DEFAULT_SETTINGS = (
    ("beta_k002_g20_m50", "beta", 20, 50, 0.02),
    ("beta_k002_g50_m50", "beta", 50, 50, 0.02),
    ("beta_k010_g50_m50", "beta", 50, 50, 0.10),
    ("beta_k002_g150_m50", "beta", 150, 50, 0.02),
    ("ar1_rho09_g42_m30", "ar1", 42, 30, 0.90),
    ("ar1_rho09_g150_m30", "ar1", 150, 30, 0.90),
)


def radius_from_variance(sample_variance, clusters, alpha):
    if clusters < 2:
        raise ValueError("At least two independent clusters are required")
    log_term = math.log(2.0 / alpha)
    return (
        np.sqrt(2.0 * sample_variance * log_term / clusters)
        + 7.0 * log_term / (3.0 * (clusters - 1))
    )


def interval(rates, alpha):
    rates = np.asarray(rates, dtype=float)
    estimate = float(rates.mean())
    sample_variance = float(rates.var(ddof=1))
    radius = float(radius_from_variance(sample_variance, len(rates), alpha))
    return max(0.0, estimate - radius), min(1.0, estimate + radius)


def matrix_decision(rates, lower, upper, alpha):
    estimates = rates.mean(axis=1)
    variances = rates.var(axis=1, ddof=1)
    radii = radius_from_variance(variances, rates.shape[1], alpha)
    return (estimates - radii > lower) & (estimates + radii < upper)


def read_cluster_rates(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "failures" not in rows[0]:
        raise ValueError(f"{path}: expected a nonempty 'failures' column")
    total_column = "trials" if "trials" in rows[0] else (
        "total" if "total" in rows[0] else None
    )
    if total_column is None:
        raise ValueError(f"{path}: expected a 'trials' or 'total' column")
    failures = np.asarray([int(row["failures"]) for row in rows], dtype=int)
    totals = np.asarray([int(row[total_column]) for row in rows], dtype=int)
    if np.any(totals <= 0) or np.any(failures < 0) or np.any(failures > totals):
        raise ValueError(f"{path}: invalid counts")
    return failures / totals, failures, totals


def beta_cluster_rates(rng, replications, clusters, size, p, kappa):
    concentration = 1.0 / kappa - 1.0
    latent = rng.beta(
        p * concentration,
        (1.0 - p) * concentration,
        size=(replications, clusters),
    )
    return rng.binomial(size, latent) / size


def ar1_cluster_rates(rng, replications, clusters, size, p, rho):
    result = np.empty((replications, clusters), dtype=float)
    threshold = norm.ppf(1.0 - p)
    innovation_scale = math.sqrt(1.0 - rho * rho)
    batch_size = 200
    for start in range(0, replications, batch_size):
        stop = min(start + batch_size, replications)
        batch = stop - start
        states = rng.standard_normal((batch, clusters))
        counts = (states > threshold).astype(np.int16)
        for _ in range(1, size):
            states = rho * states + innovation_scale * rng.standard_normal(
                (batch, clusters)
            )
            counts += states > threshold
        result[start:stop] = counts / size
    return result


def simulate_setting(rng, kind, replications, clusters, size, dependence, p):
    if kind == "beta":
        return beta_cluster_rates(
            rng, replications, clusters, size, p, dependence
        )
    return ar1_cluster_rates(
        rng, replications, clusters, size, p, dependence
    )


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="NAME=CSV",
        help="Cluster-count CSV; repeat for multiple applications",
    )
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--replications", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--lower", type=float, default=0.025)
    parser.add_argument("--upper", type=float, default=0.075)
    parser.add_argument("--target", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    applications = []
    for specification in args.case:
        if "=" not in specification:
            raise ValueError("--case must have the form NAME=CSV")
        name, raw_path = specification.split("=", 1)
        path = Path(raw_path)
        rates, failures, totals = read_cluster_rates(path)
        low, high = interval(rates, args.alpha)
        applications.append({
            "case": name,
            "source": path.name,
            "clusters": int(len(rates)),
            "failures": int(failures.sum()),
            "total": int(totals.sum()),
            "estimate": float(failures.sum() / totals.sum()),
            "mean_cluster_rate": float(rates.mean()),
            "sample_variance_cluster_rate": float(rates.var(ddof=1)),
            "lower": low,
            "upper": high,
            "certified": bool(low > args.lower and high < args.upper),
        })

    simulations = []
    if args.simulate:
        seed_sequence = np.random.SeedSequence(args.seed)
        child_seeds = seed_sequence.spawn(len(DEFAULT_SETTINGS) * 3)
        seed_index = 0
        for name, kind, clusters, size, dependence in DEFAULT_SETTINGS:
            probabilities = {}
            for label, p in (
                ("lower_null", args.lower),
                ("upper_null", args.upper),
                ("target", args.target),
            ):
                rng = np.random.default_rng(child_seeds[seed_index])
                seed_index += 1
                rates = simulate_setting(
                    rng,
                    kind,
                    args.replications,
                    clusters,
                    size,
                    dependence,
                    p,
                )
                decisions = matrix_decision(
                    rates, args.lower, args.upper, args.alpha
                )
                probabilities[label] = float(decisions.mean())
            simulations.append({
                "setting": name,
                "model": kind,
                "clusters": clusters,
                "cluster_size": size,
                "dependence_parameter": dependence,
                "replications": args.replications,
                "lower_null_error": probabilities["lower_null"],
                "upper_null_error": probabilities["upper_null"],
                "maximum_null_error": max(
                    probabilities["lower_null"],
                    probabilities["upper_null"],
                ),
                "target_retention": probabilities["target"],
            })

    payload = {
        "method": "Maurer-Pontil empirical Bernstein on cluster rates",
        "contract": {
            "lower": args.lower,
            "upper": args.upper,
            "target": args.target,
            "alpha_per_one_sided_test": args.alpha,
        },
        "applications": applications,
        "simulations": simulations,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(args.output_dir / "applications.csv", applications)
    write_csv(args.output_dir / "simulations.csv", simulations)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
