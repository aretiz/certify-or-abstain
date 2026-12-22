#!/usr/bin/env python3
"""Rigorous aggregate-moment upper bounds for r-wise-independent tails.

If N Bernoulli variables are r-wise independent with common marginal p, the
first r normalized factorial moments of their total T equal p**s.  Maximizing
a tail probability over every distribution on {0,...,N} with those moments is
a linear program.  Its dual is a degree-r polynomial majorant of the tail
indicator.  This relaxation is larger than the independent-cluster model, so
any dual bound below alpha is a valid robustness certificate for that model.

The HiGHS solution is converted to exact rational coefficients.  The constant
coefficient is then increased, using exact Fraction arithmetic, until the
polynomial majorizes the indicator at every integer total.  The reported
validated bound therefore comes from an explicit finite-grid dual witness,
not from trusting solver tolerances.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom


def moment_matrix(total_trials: int, order: int) -> np.ndarray:
    matrix = np.zeros((order + 1, total_trials + 1), dtype=float)
    matrix[0, :] = 1.0
    for degree in range(1, order + 1):
        denominator = float(math.comb(total_trials, degree))
        for total in range(degree, total_trials + 1):
            matrix[degree, total] = math.comb(total, degree) / denominator
    return matrix


def indicator(total_trials: int, cutoff: int, tail: str) -> np.ndarray:
    totals = np.arange(total_trials + 1)
    if tail == "upper":
        return (totals >= cutoff).astype(float)
    if tail == "lower":
        return (totals <= cutoff).astype(float)
    raise ValueError("tail must be 'lower' or 'upper'")


def iid_tail(total_trials: int, p: float, cutoff: int, tail: str) -> float:
    if tail == "upper":
        return float(binom.sf(cutoff - 1, total_trials, p))
    if tail == "lower":
        return float(binom.cdf(cutoff, total_trials, p))
    raise ValueError("tail must be 'lower' or 'upper'")


def exact_validate_dual(
    coefficients: Sequence[float],
    total_trials: int,
    p: float,
    cutoff: int,
    tail: str,
) -> dict[str, object]:
    rational = [Fraction(str(float(value))) for value in coefficients]
    target = indicator(total_trials, cutoff, tail)
    largest_deficit = Fraction(0)
    for total in range(total_trials + 1):
        value = Fraction(0)
        for degree, coefficient in enumerate(rational):
            if degree == 0:
                basis = Fraction(1)
            elif total < degree:
                basis = Fraction(0)
            else:
                basis = Fraction(
                    math.comb(total, degree), math.comb(total_trials, degree)
                )
            value += coefficient * basis
        deficit = Fraction(int(target[total])) - value
        if deficit > largest_deficit:
            largest_deficit = deficit

    # The rational safety term makes every checked inequality strictly valid.
    safety = Fraction(1, 10**30)
    correction = max(Fraction(0), largest_deficit) + safety
    rational[0] += correction

    minimum_slack: Fraction | None = None
    for total in range(total_trials + 1):
        value = Fraction(0)
        for degree, coefficient in enumerate(rational):
            if degree == 0:
                basis = Fraction(1)
            elif total < degree:
                basis = Fraction(0)
            else:
                basis = Fraction(
                    math.comb(total, degree), math.comb(total_trials, degree)
                )
            value += coefficient * basis
        slack = value - Fraction(int(target[total]))
        minimum_slack = slack if minimum_slack is None else min(minimum_slack, slack)
    assert minimum_slack is not None and minimum_slack >= 0

    p_fraction = Fraction(str(p))
    bound = sum(
        coefficient * (p_fraction**degree)
        for degree, coefficient in enumerate(rational)
    )
    capped = min(Fraction(1), max(Fraction(0), bound))
    return {
        "validated_bound": float(capped),
        "raw_polynomial_bound": float(bound),
        "constant_correction": float(correction),
        "minimum_exact_grid_slack": float(minimum_slack),
        "dual_coefficients": [float(value) for value in rational],
        "exact_validation": (
            "Coefficients were converted to rational numbers and checked at "
            "every integer total; the constant was increased to remove the "
            "largest exact deficit."
        ),
    }


def solve_tail_bound(
    total_trials: int,
    p: float,
    order: int,
    cutoff: int,
    tail: str,
) -> dict[str, object]:
    if not 1 <= order <= total_trials:
        raise ValueError("order must satisfy 1 <= order <= total trials")
    matrix = moment_matrix(total_trials, order)
    rhs = np.asarray([p**degree for degree in range(order + 1)], dtype=float)
    objective = indicator(total_trials, cutoff, tail)

    # Dual: min rhs' y subject to matrix' y >= objective; y is unrestricted.
    dual = linprog(
        c=rhs,
        A_ub=-matrix.T,
        b_ub=-objective,
        bounds=[(None, None)] * (order + 1),
        method="highs",
    )
    if not dual.success:
        raise RuntimeError(f"dual LP failed: {dual.message}")
    validated = exact_validate_dual(
        dual.x, total_trials, p, cutoff, tail
    )

    # The primal is included only as a numerical cross-check.
    primal = linprog(
        c=-objective,
        A_eq=matrix,
        b_eq=rhs,
        bounds=[(0.0, None)] * (total_trials + 1),
        method="highs",
    )
    primal_value = -float(primal.fun) if primal.success else None
    validated_bound = float(validated["validated_bound"])
    if primal_value is not None and primal_value > validated_bound + 2e-8:
        raise RuntimeError("validated dual bound fell below the primal value")
    return {
        "total_trials": total_trials,
        "marginal_rate": p,
        "order": order,
        "tail": tail,
        "inclusive_cutoff": cutoff,
        "iid_tail": iid_tail(total_trials, p, cutoff, tail),
        "primal_relaxation_value_numeric": primal_value,
        **validated,
    }


def solve_equivalence(
    *,
    m: int,
    clusters: int,
    observed: int,
    p_lower: float,
    p_upper: float,
    alpha: float,
    orders: Sequence[int],
) -> dict[str, object]:
    total_trials = m * clusters
    rows: list[dict[str, object]] = []
    for order in orders:
        lower = solve_tail_bound(
            total_trials, p_lower, int(order), observed, "upper"
        )
        upper = solve_tail_bound(
            total_trials, p_upper, int(order), observed, "lower"
        )
        iid_boundary = max(float(lower["iid_tail"]), float(upper["iid_tail"]))
        robust_bound = max(
            float(lower["validated_bound"]), float(upper["validated_bound"])
        )
        if iid_boundary > alpha:
            decision = "BASELINE_FAIL"
        elif robust_bound <= alpha:
            decision = "ROBUST_MOMENT_CERTIFICATE"
        else:
            decision = "UNRESOLVED"
        rows.append(
            {
                "order": int(order),
                "decision": decision,
                "iid_boundary_tail": iid_boundary,
                "validated_aggregate_upper_bound": robust_bound,
                "binding_boundary": (
                    "lower"
                    if float(lower["validated_bound"])
                    >= float(upper["validated_bound"])
                    else "upper"
                ),
                "lower_boundary": lower,
                "upper_boundary": upper,
            }
        )
    return {
        "problem": {
            "cluster_size": m,
            "clusters": clusters,
            "total_binary_outcomes": total_trials,
            "observed": observed,
            "p_lower": p_lower,
            "p_upper": p_upper,
            "alpha": alpha,
        },
        "order_results": rows,
        "guarantee": (
            "ROBUST_MOMENT_CERTIFICATE upper-bounds the tail over every "
            "aggregate-count distribution with the binomial factorial moments "
            "through that order, a superset of the independent-cluster model."
        ),
        "scope_warning": (
            "The supplied equivalence-boundary means are evaluated. Composite-"
            "null least favourability away from those boundaries is separate."
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--clusters", type=int, required=True)
    parser.add_argument("--observed", type=int, required=True)
    parser.add_argument("--p-lower", type=float, default=0.025)
    parser.add_argument("--p-upper", type=float, default=0.075)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--out", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = solve_equivalence(
        m=args.m,
        clusters=args.clusters,
        observed=args.observed,
        p_lower=args.p_lower,
        p_upper=args.p_upper,
        alpha=args.alpha,
        orders=args.orders,
    )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
