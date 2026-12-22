#!/usr/bin/env python3
"""Render the primary-contract randomized rules from exact certificates."""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def fraction(payload):
    if isinstance(payload, list):
        return Fraction(int(payload[0]), int(payload[1]))
    return Fraction(int(payload["numerator"]), int(payload["denominator"]))


def load_rule(path):
    data = json.loads(path.read_text())
    total = int(data["N"])
    values = np.zeros(total + 1, dtype=float)
    for count, payload in data["phi"].items():
        values[int(count)] = float(fraction(payload))
    return int(data["r"]), total, values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cert-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figs/fig_randomised_rules.pdf"),
    )
    args = parser.parse_args()

    sys.set_int_max_str_digits(0)
    certificates = {
        2: "baseline_r2_upper_N8173.json",
        3: "baseline_r3_upper_N7958.json",
        4: "baseline_r4_upper_N1518.json",
        5: "baseline_r5_upper_N1498.json",
    }

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True, sharey=True)
    colors = {2: "#386CB0", 3: "#7FC97F", 4: "#F0027F", 5: "#FD7F28"}

    for axis, order in zip(axes.ravel(), (2, 3, 4, 5)):
        r, total, values = load_rule(args.cert_dir / certificates[order])
        rates = np.arange(total + 1) / total
        keep = (rates >= 0.018) & (rates <= 0.09)
        axis.plot(rates[keep], values[keep], color=colors[order], linewidth=1.25)
        axis.axvline(0.025, color="0.35", linestyle="--", linewidth=0.8)
        axis.axvline(0.075, color="0.35", linestyle="--", linewidth=0.8)
        axis.set_title(f"{r}-wise, N={total:,}", fontsize=9)
        axis.grid(alpha=0.18, linewidth=0.5)

    for axis in axes[-1, :]:
        axis.set_xlabel("Empirical action rate  t/N")
    for axis in axes[:, 0]:
        axis.set_ylabel("Certification probability  phi(t)")

    axes[0, 0].set_xlim(0.018, 0.09)
    axes[0, 0].set_ylim(-0.02, 1.02)
    fig.tight_layout(pad=0.8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
