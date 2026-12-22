#!/usr/bin/env python3
"""Validated consistency audit using moment_order_upper_bound.solve_tail_bound."""

from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from moment_order_upper_bound import solve_tail_bound


def iid_gate(n, p0, p1, alpha):
    x = np.arange(n + 1)
    accepted = x[(binom.sf(x - 1, n, p0) < alpha) &
                 (binom.cdf(x, n, p1) < alpha)]
    return None if accepted.size == 0 else (int(accepted[0]), int(accepted[-1]))


@lru_cache(maxsize=50000)
def tail(n, p_text, r, cutoff, direction):
    p = float(p_text)
    if direction == "upper" and cutoff <= 0:
        return {"validated_bound": 1.0, "primal_relaxation_value_numeric": 1.0}
    if direction == "upper" and cutoff > n:
        return {"validated_bound": 0.0, "primal_relaxation_value_numeric": 0.0}
    if direction == "lower" and cutoff < 0:
        return {"validated_bound": 0.0, "primal_relaxation_value_numeric": 0.0}
    if direction == "lower" and cutoff >= n:
        return {"validated_bound": 1.0, "primal_relaxation_value_numeric": 1.0}
    try:
        return solve_tail_bound(
            total_trials=n, p=p, order=r, cutoff=cutoff, tail=direction
        )
    except RuntimeError as error:
        return fallback_tail_dual(n, p, r, cutoff, direction, str(error))


@lru_cache(maxsize=20000)
def robust_gate(n, p0, p1, alpha, r):
    bad, good = 0, n + 1
    while good - bad > 1:
        x = (bad + good) // 2
        if tail(n, str(p0), r, x, "upper")["validated_bound"] <= alpha:
            good = x
        else:
            bad = x
    lower = good

    good, bad = -1, n
    while bad - good > 1:
        x = (good + bad) // 2
        if tail(n, str(p1), r, x, "lower")["validated_bound"] <= alpha:
            good = x
        else:
            bad = x
    return lower, good


def factorial_matrix(n, r):
    a = np.ones((r + 1, n + 1), dtype=float)
    for degree in range(1, r + 1):
        denominator = comb(n, degree)
        a[degree] = np.fromiter(
            (comb(k, degree) / denominator for k in range(n + 1)),
            dtype=float,
            count=n + 1,
        )
    return a


def fallback_tail_dual(n, p_float, r, cutoff, direction, original_error):
    """Validated dual-only fallback when HiGHS cannot solve the primal.

    A feasible dual polynomial is sufficient for a valid upper bound and hence
    for constructing a conservative robust gate. Several row scalings are
    tried; every returned polynomial is converted to rationals and checked at
    every integer total by exact_dual.
    """
    lo, hi = (cutoff, n) if direction == "upper" else (0, cutoff)
    p = Fraction(str(p_float))
    a = factorial_matrix(n, r)
    b = np.array([1.0] + [p_float**d for d in range(1, r + 1)])
    objective = np.zeros(n + 1)
    objective[lo:hi + 1] = 1.0
    candidates = []
    errors = [original_error]
    for exponent in (0.0, 0.25, 0.5, 0.75, 1.0):
        scale = np.array(
            [1.0] + [p_float**(-exponent*d) for d in range(1, r + 1)]
        )
        aa, bb = scale[:, None] * a, scale * b
        dual = linprog(
            bb,
            A_ub=-aa.T,
            b_ub=-objective,
            bounds=[(None, None)] * (r + 1),
            method="highs",
        )
        if not dual.success:
            errors.append(f"scale={exponent}: {dual.message}")
            continue
        validated = exact_dual(
            n, p, r, lo, hi, np.asarray(dual.x) * scale
        )
        candidates.append((validated["validated_bound"], validated, exponent))
    if not candidates:
        raise RuntimeError("dual fallback failed: " + " | ".join(errors))
    _, validated, exponent = min(candidates, key=lambda item: item[0])
    return {
        "total_trials": n,
        "marginal_rate": p_float,
        "order": r,
        "tail": direction,
        "inclusive_cutoff": cutoff,
        "iid_tail": float(
            binom.sf(cutoff - 1, n, p_float)
            if direction == "upper"
            else binom.cdf(cutoff, n, p_float)
        ),
        "primal_relaxation_value_numeric": float("nan"),
        "validated_bound": validated["validated_bound"],
        "fallback": "exactly_validated_dual_only",
        "fallback_scaling_exponent": exponent,
        "original_error": original_error,
        "exact_dual": validated,
    }


def solve_square_exact(matrix, rhs):
    size = len(rhs)
    augmented = [list(matrix[i]) + [rhs[i]] for i in range(size)]
    for column in range(size):
        pivot = next((row for row in range(column, size)
                      if augmented[row][column] != 0), None)
        if pivot is None:
            raise ValueError("singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            scale = augmented[row][column]
            if scale:
                augmented[row] = [
                    augmented[row][j] - scale * augmented[column][j]
                    for j in range(size + 1)
                ]
    return [augmented[i][-1] for i in range(size)]


def exact_weights(n, p, r, support):
    s = len(support)
    full = [[Fraction(1) for _ in support]]
    for degree in range(1, r + 1):
        full.append([
            Fraction(comb(k, degree), comb(n, degree)) for k in support
        ])
    target = [Fraction(1)] + [p**degree for degree in range(1, r + 1)]
    for chosen_rows in combinations(range(r + 1), s):
        try:
            weights = solve_square_exact(
                [[full[row][column] for column in range(s)]
                 for row in chosen_rows],
                [target[row] for row in chosen_rows],
            )
        except ValueError:
            continue
        if all(
            sum(full[row][column] * weights[column] for column in range(s))
            == target[row]
            for row in range(r + 1)
        ):
            return weights
    return None


def exact_primal_from_numeric(n, p, r, lo, hi, numeric_weights):
    positive = np.flatnonzero(numeric_weights > 1e-9).tolist()
    candidates = [positive]
    if len(positive) > r + 1:
        candidates.append(sorted(
            np.argsort(numeric_weights)[-(r + 1):].astype(int).tolist()
        ))
    for support in candidates:
        if not support or len(support) > r + 1:
            continue
        weights = exact_weights(n, p, r, support)
        if weights is None or any(weight < 0 for weight in weights):
            continue
        value = sum(weight for k, weight in zip(support, weights) if lo <= k <= hi)
        return {
            "certified": True,
            "support": support,
            "weights_exact": [str(weight) for weight in weights],
            "weights": [float(weight) for weight in weights],
            "probability_exact": str(value),
            "probability": float(value),
        }
    return {"certified": False}


def exact_dual(n, p, r, lo, hi, coefficients):
    coeff = [Fraction(str(float(value))) for value in coefficients]
    deficit = Fraction(0)
    for k in range(n + 1):
        value = coeff[0] + sum(
            coeff[degree] * Fraction(comb(k, degree), comb(n, degree))
            for degree in range(1, r + 1)
        )
        target = Fraction(int(lo <= k <= hi))
        deficit = max(deficit, target - value)
    coeff[0] += deficit
    bound = coeff[0] + sum(coeff[d] * p**d for d in range(1, r + 1))
    minimum_slack = min(
        coeff[0] + sum(
            coeff[d] * Fraction(comb(k, d), comb(n, d))
            for d in range(1, r + 1)
        ) - Fraction(int(lo <= k <= hi))
        for k in range(n + 1)
    )
    return {
        "validated_bound": float(bound),
        "validated_bound_exact": str(bound),
        "constant_correction_exact": str(deficit),
        "minimum_grid_slack_exact": str(minimum_slack),
    }


def interval_problem(n, p_float, r, lo, hi):
    p = Fraction(str(p_float))
    a = factorial_matrix(n, r)
    b = np.array([1.0] + [p_float**d for d in range(1, r + 1)])
    objective = np.zeros(n + 1)
    objective[lo:hi + 1] = 1.0
    attempts = [0.0, 0.5, 1.0]
    best = None
    errors = []
    for exponent in attempts:
        scale = np.array([1.0] + [p_float**(-exponent*d) for d in range(1, r + 1)])
        aa, bb = scale[:, None] * a, scale * b
        primal = linprog(-objective, A_eq=aa, b_eq=bb,
                         bounds=(0.0, None), method="highs")
        dual = linprog(bb, A_ub=-aa.T, b_ub=-objective,
                       bounds=[(None, None)] * (r + 1), method="highs")
        if not primal.success or not dual.success:
            errors.append({"exponent": exponent,
                           "primal": primal.message, "dual": dual.message})
            continue
        original_coefficients = np.asarray(dual.x) * scale
        validated = exact_dual(n, p, r, lo, hi, original_coefficients)
        witness = exact_primal_from_numeric(
            n, p, r, lo, hi, np.asarray(primal.x)
        )
        candidate = {
            "scaling_exponent": exponent,
            "numeric_primal": float(-primal.fun),
            "numeric_dual": float(dual.fun),
            "maximum_unscaled_moment_residual": float(
                np.max(np.abs(a @ np.asarray(primal.x) - b))
            ),
            "exact_witness": witness,
            "exact_dual": validated,
        }
        if best is None or validated["validated_bound"] < best["exact_dual"]["validated_bound"]:
            best = candidate
    if best is None:
        return {"solved": False, "errors": errors}
    best["solved"] = True
    best["errors"] = errors
    return best


@lru_cache(maxsize=10000)
def original_gate_audit(n, p0, p1, alpha, r):
    gate = iid_gate(n, p0, p1, alpha)
    if gate is None:
        return {"iid_gate": None}
    lo, hi = gate
    lower = interval_problem(n, p0, r, lo, hi)
    upper = interval_problem(n, p1, r, lo, hi)
    witnesses = [
        item.get("exact_witness", {}).get("probability")
        for item in (lower, upper)
        if item.get("solved")
    ]
    witnesses = [value for value in witnesses if value is not None]
    bounds = [
        item["exact_dual"]["validated_bound"]
        for item in (lower, upper) if item.get("solved")
    ]
    return {
        "iid_gate": [lo, hi],
        "lower_boundary": lower,
        "upper_boundary": upper,
        "certified_worst_case_lower_bound": max(witnesses) if witnesses else None,
        "validated_worst_case_upper_bound": max(bounds) if bounds else None,
        "exactly_invalidated": bool(witnesses and max(witnesses) > alpha),
    }


def analyse_cases(cases, orders, p0, p1, alpha, output):
    rows = []
    rule_cache = {}
    for case in cases.itertuples(index=False):
        n, observed = int(case.total), int(case.observed)
        iid = iid_gate(n, p0, p1, alpha)
        for r in orders:
            started = time.time()
            gate = robust_gate(n, p0, p1, alpha, r)
            lower = tail(n, str(p0), r, observed, "upper")
            upper = tail(n, str(p1), r, observed, "lower")
            key = (n, r)
            if key not in rule_cache:
                rule_cache[key] = original_gate_audit(n, p0, p1, alpha, r)
                (output / f"rule_N{n}_r{r}.json").write_text(
                    json.dumps(rule_cache[key], indent=2) + "\n"
                )
            rule = rule_cache[key]
            row = {
                "case": str(case.case), "total": n, "observed": observed,
                "order": r,
                "iid_gate_lower": None if iid is None else iid[0],
                "iid_gate_upper": None if iid is None else iid[1],
                "iid_decision": bool(iid and iid[0] <= observed <= iid[1]),
                "robust_gate_lower": gate[0], "robust_gate_upper": gate[1],
                "robust_gate_nonempty": gate[0] <= gate[1],
                "lower_robust_p_bound": lower["validated_bound"],
                "upper_robust_p_bound": upper["validated_bound"],
                "robust_decision": bool(lower["validated_bound"] <= alpha and
                                        upper["validated_bound"] <= alpha),
                "original_gate_size_lower_bound": rule.get("certified_worst_case_lower_bound"),
                "original_gate_size_upper_bound": rule.get("validated_worst_case_upper_bound"),
                "original_gate_exactly_invalidated": rule.get("exactly_invalidated"),
                "elapsed_seconds": time.time() - started,
            }
            rows.append(row)
            print(
                f"{row['case']}: r={r} iid={row['iid_decision']} "
                f"robust={row['robust_decision']} gate={gate} "
                f"rule-size=[{row['original_gate_size_lower_bound']},"
                f"{row['original_gate_size_upper_bound']}]",
                flush=True,
            )
    return pd.DataFrame(rows)


def minimum_n_candidate(r, p0, p1, alpha, maximum):
    high = 32
    while high <= maximum and robust_gate(high, p0, p1, alpha, r)[0] > robust_gate(high, p0, p1, alpha, r)[1]:
        print(f"minimum-N r={r}: N={high} empty", flush=True)
        high *= 2
    if high > maximum:
        return {"order": r, "candidate": None, "searched_through": maximum}
    low = high // 2
    while high - low > 1:
        middle = (low + high) // 2
        gate = robust_gate(middle, p0, p1, alpha, r)
        if gate[0] <= gate[1]:
            high = middle
        else:
            low = middle
    gate = robust_gate(high, p0, p1, alpha, r)
    return {"order": r, "candidate_under_monotonicity": high,
            "gate": list(gate),
            "warning": "Prove monotonicity before calling this a global minimum."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases")
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--p-lower", type=float, default=0.025)
    parser.add_argument("--p-upper", type=float, default=0.075)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-cases", action="store_true")
    parser.add_argument("--compute-minimum-n", action="store_true")
    parser.add_argument("--minimum-n-maximum", type=int, default=20000)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    report = {"orders": args.orders, "contract": {
        "p_lower": args.p_lower, "p_upper": args.p_upper, "alpha": args.alpha}}
    if not args.skip_cases:
        cases = pd.read_csv(args.cases)
        details = analyse_cases(cases, args.orders, args.p_lower,
                                args.p_upper, args.alpha, output)
        details.to_csv(output / "validated_consistency_results.csv", index=False)
        report["robust_certifications_by_order"] = {
            str(r): int(details.loc[details.order == r, "robust_decision"].sum())
            for r in args.orders
        }
        report["exact_rule_invalidations_by_order"] = {
            str(r): int(details.loc[details.order == r,
                                    "original_gate_exactly_invalidated"].sum())
            for r in args.orders
        }
    if args.compute_minimum_n:
        minima = [minimum_n_candidate(r, args.p_lower, args.p_upper,
                                      args.alpha, args.minimum_n_maximum)
                  for r in args.orders]
        pd.DataFrame(minima).to_csv(output / "minimum_n_candidates.csv", index=False)
        report["minimum_n_candidates"] = minima
    report["guarantee"] = (
        "Robust gates and evidence decisions use rationally validated tail duals. "
        "Rule-level size is bracketed by an exact feasible witness when recovered "
        "and an exact rational dual majorant checked at every integer total."
    )
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
