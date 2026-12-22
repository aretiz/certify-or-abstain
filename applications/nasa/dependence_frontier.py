#!/usr/bin/env python3
"""Dependence sensitivity for clustered binary equivalence certification.

This is research code for exploring least-favourable finite exchangeable
within-cluster laws.  It is intentionally explicit about what is exact:

* For cluster size m=3, the moment-constrained feasible set is a line segment.
  The code searches that complete segment on a dense grid and refines every
  detected local maximum.
* For m>3, the code enumerates every polytope vertex and then runs constrained
  multistart nonlinear optimization.  This is a strong numerical search, not a
  proof of global optimality.

The random variable K is the number of failures in one cluster of size m.
An exchangeable binary law is represented by weights

    w[k] = P(K = k),  k = 0, ..., m.

For marginal failure probability p and pairwise correlation rho, the weights
satisfy

    sum w[k]                 = 1
    sum k w[k]               = m p
    sum k(k-1) w[k]          = m(m-1) [p^2 + rho p(1-p)].

Across n independent clusters, the total failure count has distribution w^*n
(the n-fold convolution).  The objective is an inclusive lower or upper tail
probability of that total.

This file is released as research code without warranty.  Validate any final
statistical procedure independently before using it for a publication claim.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import LinearConstraint, minimize, minimize_scalar
from scipy.signal import fftconvolve
from scipy.stats import binom


TOL = 1e-9


@dataclass
class TailResult:
    value: float
    weights: list[float]
    vertex_value: float
    vertex_weights: list[float]
    interior_gain: float
    support_size: int
    vertex_support_size: int
    equality_error: float
    solver: str
    successful_local_runs: int


def moment_matrix(m: int) -> np.ndarray:
    k = np.arange(m + 1, dtype=float)
    return np.vstack((np.ones(m + 1), k, k * (k - 1.0)))


def moment_rhs(m: int, p: float, rho: float) -> np.ndarray:
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must be in [-1, 1]")
    pair = p * p + rho * p * (1.0 - p)
    return np.array((1.0, m * p, m * (m - 1.0) * pair), dtype=float)


def enumerate_vertices(m: int, p: float, rho: float, tol: float = TOL) -> list[np.ndarray]:
    """Enumerate all basic feasible laws (support size at most three)."""
    A = moment_matrix(m)
    b = moment_rhs(m, p, rho)
    vertices: list[np.ndarray] = []

    for size in (1, 2, 3):
        for support in itertools.combinations(range(m + 1), size):
            As = A[:, support]
            x, _, _, _ = np.linalg.lstsq(As, b, rcond=None)
            if np.linalg.norm(As @ x - b, ord=np.inf) > 2e-8:
                continue
            if np.min(x) < -tol:
                continue
            w = np.zeros(m + 1, dtype=float)
            w[list(support)] = np.maximum(x, 0.0)
            if abs(w.sum() - 1.0) > 2e-8:
                continue
            w /= w.sum()
            if np.linalg.norm(A @ w - b, ord=np.inf) > 5e-8:
                continue
            if not any(np.linalg.norm(w - old, ord=np.inf) < 1e-8 for old in vertices):
                vertices.append(w)

    if not vertices:
        raise ValueError(
            f"No feasible exchangeable law found for m={m}, p={p}, rho={rho}. "
            "The requested moments may be infeasible."
        )
    return vertices


def _convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) * len(b) < 20_000:
        out = np.convolve(a, b)
    else:
        out = fftconvolve(a, b)
    out[np.abs(out) < 5e-15] = 0.0
    return out


def convolution_power(w: np.ndarray, exponent: int) -> np.ndarray:
    if exponent < 0:
        raise ValueError("exponent must be nonnegative")
    result = np.array((1.0,))
    base = np.asarray(w, dtype=float)
    power = exponent
    while power:
        if power & 1:
            result = _convolve(result, base)
        power >>= 1
        if power:
            base = _convolve(base, base)
    return result


def _cdf(dist: np.ndarray, cutoff: int) -> float:
    if cutoff < 0:
        return 0.0
    if cutoff >= len(dist) - 1:
        return float(dist.sum())
    return float(dist[: cutoff + 1].sum())


def _upper_tail(dist: np.ndarray, cutoff: int) -> float:
    if cutoff <= 0:
        return float(dist.sum())
    if cutoff > len(dist) - 1:
        return 0.0
    return float(dist[cutoff:].sum())


def tail_value(w: np.ndarray, n: int, cutoff: int, tail: str) -> float:
    dist = convolution_power(w, n)
    if tail == "lower":
        return _cdf(dist, cutoff)
    if tail == "upper":
        return _upper_tail(dist, cutoff)
    raise ValueError("tail must be 'lower' or 'upper'")


def tail_value_and_gradient(
    w: np.ndarray, n: int, cutoff: int, tail: str
) -> tuple[float, np.ndarray]:
    """Tail probability and its exact polynomial gradient in w."""
    if n < 1:
        raise ValueError("n must be positive")
    dist_nm1 = convolution_power(w, n - 1)
    dist_n = _convolve(dist_nm1, w)
    m = len(w) - 1
    grad = np.empty(m + 1, dtype=float)

    if tail == "lower":
        value = _cdf(dist_n, cutoff)
        for k in range(m + 1):
            grad[k] = n * _cdf(dist_nm1, cutoff - k)
    elif tail == "upper":
        value = _upper_tail(dist_n, cutoff)
        for k in range(m + 1):
            grad[k] = n * _upper_tail(dist_nm1, cutoff - k)
    else:
        raise ValueError("tail must be 'lower' or 'upper'")
    return value, grad


class CachedObjective:
    def __init__(self, n: int, cutoff: int, tail: str):
        self.n = n
        self.cutoff = cutoff
        self.tail = tail
        self.last_w: np.ndarray | None = None
        self.last_value: float | None = None
        self.last_grad: np.ndarray | None = None

    def _compute(self, w: np.ndarray) -> None:
        if self.last_w is None or np.linalg.norm(w - self.last_w, ord=np.inf) > 1e-14:
            value, grad = tail_value_and_gradient(w, self.n, self.cutoff, self.tail)
            self.last_w = np.array(w, copy=True)
            self.last_value = value
            self.last_grad = grad

    def fun(self, w: np.ndarray) -> float:
        self._compute(w)
        return -float(self.last_value)

    def jac(self, w: np.ndarray) -> np.ndarray:
        self._compute(w)
        return -np.asarray(self.last_grad)


def _result(
    best_value: float,
    best_w: np.ndarray,
    vertex_value: float,
    vertex_w: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    solver: str,
    successful_runs: int,
) -> TailResult:
    return TailResult(
        value=float(best_value),
        weights=[float(x) for x in best_w],
        vertex_value=float(vertex_value),
        vertex_weights=[float(x) for x in vertex_w],
        interior_gain=float(best_value - vertex_value),
        support_size=int(np.sum(best_w > 1e-8)),
        vertex_support_size=int(np.sum(vertex_w > 1e-8)),
        equality_error=float(np.linalg.norm(A @ best_w - b, ord=np.inf)),
        solver=solver,
        successful_local_runs=successful_runs,
    )


def optimize_m3(
    n: int,
    p: float,
    rho: float,
    cutoff: int,
    tail: str,
    grid_points: int,
) -> TailResult:
    vertices = enumerate_vertices(3, p, rho)
    if len(vertices) == 1:
        w = vertices[0]
        value = tail_value(w, n, cutoff, tail)
        A, b = moment_matrix(3), moment_rhs(3, p, rho)
        return _result(value, w, value, w, A, b, "exact-degenerate-m3", 1)

    # A one-dimensional polytope has two endpoints.  Choose the farthest pair
    # to protect against duplicate basic representations in degenerate cases.
    endpoint_a, endpoint_b = max(
        itertools.combinations(vertices, 2),
        key=lambda pair: np.linalg.norm(pair[0] - pair[1]),
    )
    vertex_values = [tail_value(v, n, cutoff, tail) for v in vertices]
    vertex_idx = int(np.argmax(vertex_values))
    vertex_value = vertex_values[vertex_idx]
    vertex_w = vertices[vertex_idx]

    grid_points = max(101, int(grid_points))
    lambdas = np.linspace(0.0, 1.0, grid_points)
    values = np.empty(grid_points, dtype=float)
    for i, lam in enumerate(lambdas):
        w = (1.0 - lam) * endpoint_a + lam * endpoint_b
        values[i] = tail_value(w, n, cutoff, tail)

    candidates: list[tuple[float, float]] = [
        (float(values[0]), 0.0),
        (float(values[-1]), 1.0),
        (float(values.max()), float(lambdas[int(values.argmax())])),
    ]
    local_indices = np.flatnonzero(
        (values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])
    ) + 1
    successful = 0
    for idx in local_indices:
        lo, hi = float(lambdas[idx - 1]), float(lambdas[idx + 1])

        def negative_value(lam: float) -> float:
            w = (1.0 - lam) * endpoint_a + lam * endpoint_b
            return -tail_value(w, n, cutoff, tail)

        opt = minimize_scalar(
            negative_value,
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-13},
        )
        if opt.success:
            successful += 1
            candidates.append((-float(opt.fun), float(opt.x)))

    best_value, best_lambda = max(candidates, key=lambda item: item[0])
    best_w = (1.0 - best_lambda) * endpoint_a + best_lambda * endpoint_b
    A, b = moment_matrix(3), moment_rhs(3, p, rho)
    return _result(
        best_value,
        best_w,
        vertex_value,
        vertex_w,
        A,
        b,
        f"full-segment-m3-grid-{grid_points}",
        successful,
    )


def optimize_general(
    m: int,
    n: int,
    p: float,
    rho: float,
    cutoff: int,
    tail: str,
    starts: int,
    seed: int,
    maxiter: int,
) -> TailResult:
    vertices = enumerate_vertices(m, p, rho)
    vertex_values = np.array([tail_value(v, n, cutoff, tail) for v in vertices])
    vertex_idx = int(np.argmax(vertex_values))
    vertex_value = float(vertex_values[vertex_idx])
    vertex_w = vertices[vertex_idx]

    order = np.argsort(vertex_values)[::-1]
    initial: list[np.ndarray] = [vertices[i] for i in order[: min(12, len(order))]]
    initial.append(np.mean(np.stack(vertices), axis=0))

    rng = np.random.default_rng(seed)
    if len(vertices) >= 2:
        for _ in range(max(0, starts)):
            count = int(rng.integers(2, min(8, len(vertices)) + 1))
            chosen = rng.choice(len(vertices), size=count, replace=False)
            mixture = rng.dirichlet(np.ones(count))
            initial.append(sum(a * vertices[i] for a, i in zip(mixture, chosen)))

    A, b = moment_matrix(m), moment_rhs(m, p, rho)
    constraint = LinearConstraint(A, b, b)
    bounds = [(0.0, 1.0)] * (m + 1)
    objective = CachedObjective(n, cutoff, tail)
    best_value, best_w = vertex_value, np.array(vertex_w, copy=True)
    successful = 0

    for x0 in initial:
        opt = minimize(
            objective.fun,
            np.asarray(x0),
            jac=objective.jac,
            method="SLSQP",
            bounds=bounds,
            constraints=(constraint,),
            options={"ftol": 1e-12, "maxiter": maxiter, "disp": False},
        )
        if not opt.success:
            continue
        w = np.maximum(opt.x, 0.0)
        if np.linalg.norm(A @ w - b, ord=np.inf) > 2e-7:
            continue
        successful += 1
        value = tail_value(w, n, cutoff, tail)
        if value > best_value:
            best_value, best_w = value, w

    return _result(
        best_value,
        best_w,
        vertex_value,
        vertex_w,
        A,
        b,
        f"multistart-slsqp-{len(initial)}-initializations",
        successful,
    )


def solve_tail(
    m: int,
    n: int,
    p: float,
    rho: float,
    cutoff: int,
    tail: str,
    starts: int = 20,
    seed: int = 1,
    maxiter: int = 1000,
    grid_points: int = 2001,
) -> TailResult:
    if m < 2:
        raise ValueError("m must be at least 2")
    if n < 1:
        raise ValueError("number of clusters must be positive")
    if m == 3:
        return optimize_m3(n, p, rho, cutoff, tail, grid_points)
    return optimize_general(m, n, p, rho, cutoff, tail, starts, seed, maxiter)


def read_cluster_csv(
    path: Path, failures_column: str, trials_column: str
) -> tuple[int, int, int]:
    failures: list[int] = []
    trials: list[int] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header")
        missing = {failures_column, trials_column} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            f = int(row[failures_column])
            t = int(row[trials_column])
            if t < 1 or f < 0 or f > t:
                raise ValueError(f"Invalid counts on CSV row {row_number}")
            failures.append(f)
            trials.append(t)
    if not failures:
        raise ValueError("CSV has no data rows")
    if len(set(trials)) != 1:
        raise ValueError(
            "This version requires equal cluster sizes. Standardize the number "
            "of windows per series before using frontier mode."
        )
    return len(failures), trials[0], sum(failures)


def get_counts(args: argparse.Namespace) -> tuple[int, int, int]:
    if args.csv:
        return read_cluster_csv(
            Path(args.csv), args.failures_column, args.trials_column
        )
    values = (args.clusters, args.m, args.observed)
    if any(value is None for value in values):
        raise ValueError(
            "Provide --csv, or provide all of --clusters, --m, and --observed."
        )
    n, m, observed = (int(x) for x in values)
    if n < 1 or m < 2 or not 0 <= observed <= n * m:
        raise ValueError("Invalid clusters, m, or observed total")
    return n, m, observed


def command_demo(args: argparse.Namespace) -> int:
    result = solve_tail(
        m=3,
        n=20,
        p=0.075,
        rho=0.705,
        cutoff=3,
        tail="lower",
        grid_points=args.grid_points,
    )
    payload = {
        "problem": {
            "m": 3,
            "clusters": 20,
            "p": 0.075,
            "rho": 0.705,
            "tail": "P(total failures <= 3)",
        },
        "result": asdict(result),
        "expected_approximately": {
            "interior_value": 0.4378725,
            "best_vertex_value": 0.4185669,
            "interior_gain": 0.0193055,
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def command_optimize(args: argparse.Namespace) -> int:
    result = solve_tail(
        m=args.m,
        n=args.clusters,
        p=args.p,
        rho=args.rho,
        cutoff=args.cutoff,
        tail=args.tail,
        starts=args.starts,
        seed=args.seed,
        maxiter=args.maxiter,
        grid_points=args.grid_points,
    )
    payload = {
        "problem": {
            "m": args.m,
            "clusters": args.clusters,
            "p": args.p,
            "rho": args.rho,
            "tail": args.tail,
            "inclusive_cutoff": args.cutoff,
        },
        "result": asdict(result),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _frontier_row(
    rho: float,
    n: int,
    m: int,
    observed: int,
    p_lower: float,
    p_upper: float,
    args: argparse.Namespace,
    index: int,
) -> dict[str, float | int | str]:
    lower = solve_tail(
        m,
        n,
        p_lower,
        rho,
        observed,
        "upper",
        args.starts,
        args.seed + 2 * index,
        args.maxiter,
        args.grid_points,
    )
    upper = solve_tail(
        m,
        n,
        p_upper,
        rho,
        observed,
        "lower",
        args.starts,
        args.seed + 2 * index + 1,
        args.maxiter,
        args.grid_points,
    )
    return {
        "rho": float(rho),
        "lower_boundary_upper_tail": lower.value,
        "upper_boundary_lower_tail": upper.value,
        "equivalence_boundary_p": max(lower.value, upper.value),
        "vertex_lower_boundary_upper_tail": lower.vertex_value,
        "vertex_upper_boundary_lower_tail": upper.vertex_value,
        "vertex_equivalence_boundary_p": max(lower.vertex_value, upper.vertex_value),
        "max_interior_gain": max(lower.interior_gain, upper.interior_gain),
        "lower_support": lower.support_size,
        "upper_support": upper.support_size,
        "lower_solver": lower.solver,
        "upper_solver": upper.solver,
    }


def command_frontier(args: argparse.Namespace) -> int:
    if not 0.0 <= args.p_lower < args.p_upper <= 1.0:
        raise ValueError("Require 0 <= p-lower < p-upper <= 1")
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if args.rho_steps < 1:
        raise ValueError("rho-steps must be positive")
    if not -1.0 <= args.rho_min <= args.rho_max <= 1.0:
        raise ValueError("Require -1 <= rho-min <= rho-max <= 1")

    n, m, observed = get_counts(args)
    rhos = np.linspace(args.rho_min, args.rho_max, args.rho_steps)
    rows: list[dict[str, float | int | str]] = []
    for index, rho in enumerate(rhos):
        row = _frontier_row(
            float(rho), n, m, observed, args.p_lower, args.p_upper, args, index
        )
        rows.append(row)
        print(
            f"[{index + 1:>3}/{len(rhos)}] rho={rho:.4f} "
            f"boundary-p={row['equivalence_boundary_p']:.6g}",
            file=sys.stderr,
        )

    running_lower = 0.0
    running_upper = 0.0
    running_vertex_lower = 0.0
    running_vertex_upper = 0.0
    rho_first_not_certified: float | None = None
    rho_last_certified: float | None = None
    for row in rows:
        running_lower = max(running_lower, float(row["lower_boundary_upper_tail"]))
        running_upper = max(running_upper, float(row["upper_boundary_lower_tail"]))
        running_vertex_lower = max(
            running_vertex_lower, float(row["vertex_lower_boundary_upper_tail"])
        )
        running_vertex_upper = max(
            running_vertex_upper, float(row["vertex_upper_boundary_lower_tail"])
        )
        row["allowed_rho_lower_boundary_p"] = running_lower
        row["allowed_rho_upper_boundary_p"] = running_upper
        row["allowed_rho_equivalence_p"] = max(running_lower, running_upper)
        row["allowed_rho_vertex_equivalence_p"] = max(
            running_vertex_lower, running_vertex_upper
        )
        row["certified_at_alpha"] = int(
            float(row["allowed_rho_equivalence_p"]) <= args.alpha
        )
        if float(row["allowed_rho_equivalence_p"]) <= args.alpha:
            rho_last_certified = float(row["rho"])
        elif rho_first_not_certified is None:
            rho_first_not_certified = float(row["rho"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    iid_lower = float(binom.sf(observed - 1, n * m, args.p_lower))
    iid_upper = float(binom.cdf(observed, n * m, args.p_upper))
    summary = {
        "clusters": n,
        "cluster_size": m,
        "observed_total_failures": observed,
        "observed_rate": observed / (n * m),
        "equivalence_bounds": [args.p_lower, args.p_upper],
        "alpha": args.alpha,
        "rho_last_certified_grid": rho_last_certified,
        "rho_first_not_certified_grid": rho_first_not_certified,
        "iid_binomial_boundary_p": max(iid_lower, iid_upper),
        "frontier_csv": str(out.resolve()),
        "warning": (
            "Boundary means were used. A final composite-null test also requires "
            "a proof or numerical check that the least-favourable mean occurs at "
            "the equivalence boundary. For m>3, optimization is multistart and is "
            "not a proof of the global optimum."
        ),
    }
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def add_solver_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--starts",
        type=int,
        default=20,
        help="random feasible multistarts for m>3 (default: 20)",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument(
        "--grid-points",
        type=int,
        default=2001,
        help="line-segment grid size for m=3 (default: 2001)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Explore least-favourable exchangeable cluster laws."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="reproduce the four-support counterexample")
    demo.add_argument("--grid-points", type=int, default=5001)
    demo.set_defaults(func=command_demo)

    optimize = subparsers.add_parser(
        "optimize", help="maximize one convolution-tail probability"
    )
    optimize.add_argument("--m", type=int, required=True, help="windows per cluster")
    optimize.add_argument("--clusters", type=int, required=True)
    optimize.add_argument("--p", type=float, required=True)
    optimize.add_argument("--rho", type=float, required=True)
    optimize.add_argument("--tail", choices=("lower", "upper"), required=True)
    optimize.add_argument("--cutoff", type=int, required=True, help="inclusive total-count cutoff")
    add_solver_arguments(optimize)
    optimize.set_defaults(func=command_optimize)

    frontier = subparsers.add_parser(
        "frontier", help="compute a grid approximation to the dependence frontier"
    )
    frontier.add_argument("--csv", help="CSV with one row per cluster")
    frontier.add_argument("--failures-column", default="failures")
    frontier.add_argument("--trials-column", default="trials")
    frontier.add_argument("--clusters", type=int)
    frontier.add_argument("--m", type=int, help="equal windows per cluster")
    frontier.add_argument("--observed", type=int, help="total observed failures")
    frontier.add_argument("--p-lower", type=float, required=True)
    frontier.add_argument("--p-upper", type=float, required=True)
    frontier.add_argument("--alpha", type=float, default=0.05)
    frontier.add_argument("--rho-min", type=float, default=0.0)
    frontier.add_argument("--rho-max", type=float, default=1.0)
    frontier.add_argument("--rho-steps", type=int, default=51)
    frontier.add_argument("--out", default="dependence_frontier.csv")
    add_solver_arguments(frontier)
    frontier.set_defaults(func=command_frontier)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
