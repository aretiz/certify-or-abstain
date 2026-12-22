#!/usr/bin/env python3
"""Verify the compact application tables using only the Python standard library."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(left: float, right: float, tolerance: float = 1e-12) -> None:
    if not math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"{left!r} != {right!r}")


def verify_qwen() -> None:
    summary = json.loads((ROOT / "qwen" / "summary.json").read_text())
    rows = read_csv(ROOT / "qwen" / "failure_count_histogram.csv")
    prompts = sum(int(row["prompt_count"]) for row in rows)
    failures = sum(
        int(row["failures_per_prompt"]) * int(row["prompt_count"])
        for row in rows
    )
    m = int(summary["generations_per_prompt"])
    total = prompts * m
    p = failures / total
    joint = sum(
        int(row["prompt_count"])
        * int(row["failures_per_prompt"])
        * (int(row["failures_per_prompt"]) - 1)
        / (m * (m - 1))
        for row in rows
    ) / prompts
    rho = (joint - p * p) / (p * (1 - p))
    design_effect = 1 + (m - 1) * rho
    assert prompts == summary["prompts"] == 180
    assert total == summary["total_generations"] == 9000
    assert failures == summary["failures"] == 436
    close(p, summary["failure_rate"])
    close(rho, summary["empirical_pairwise_correlation"])
    close(design_effect, summary["design_effect"])
    close(total / design_effect, summary["effective_n_diagnostic"])
    for result in summary["count_decisions"].values():
        inside = result["gate"][0] <= failures <= result["gate"][1]
        assert inside is result["certified"]
    print("Qwen summary: VERIFIED")


def verify_ptbxl() -> None:
    summary = json.loads((ROOT / "ptbxl" / "summary.json").read_text())
    rows = read_csv(ROOT / "ptbxl" / "position_results.csv")
    assert len(rows) == 10
    assert {int(row["patients"]) for row in rows} == {summary["heldout_patients"]}
    iid = [int(row["position"]) for row in rows if row["iid_certified"] == "true"]
    r4 = [int(row["position"]) for row in rows if row["r4_certified"] == "true"]
    r2 = [int(row["position"]) for row in rows if row["r2_certified"] == "true"]
    assert len(iid) == summary["iid_certified_positions"] == 10
    assert r4 == summary["four_wise_certified_positions"] == [0, 3, 9]
    assert r2 == summary["pairwise_certified_positions"] == []
    primary = next(row for row in rows if row["prespecified"] == "true")
    assert int(primary["position"]) == summary["prespecified_position"] == 4
    assert primary["r4_certified"] == "false"
    print("PTB-XL summary: VERIFIED")


def verify_nasa() -> None:
    summary = json.loads((ROOT / "nasa" / "summary.json").read_text())
    rows = read_csv(ROOT / "nasa" / "order_frontier_by_group.csv")
    totals = {
        column: sum(int(row[column]) for row in rows)
        for column in (
            "designs",
            "r2_attacks",
            "r4_certificates",
            "r2_attack_and_r4_certificate",
        )
    }
    assert totals["designs"] == summary["iid_certified_subsampled_designs"] == 93
    assert totals["r2_attacks"] == summary["explicit_pairwise_independent_cluster_attacks"] == 81
    assert totals["r4_certificates"] == summary["four_wise_certificates"] == 34
    assert totals["r2_attack_and_r4_certificate"] == summary["r2_attack_and_r4_certificate"] == 27
    assert totals["designs"] - totals["r2_attacks"] == summary["unresolved_after_pairwise_attack_search"] == 12

    # Every campaign design against the exact design-level sets (certs/nasa_designs.json).
    exact = json.loads((ROOT.parent / "certs" / "nasa_designs.json").read_text())["nasa_designs"]
    details = read_csv(ROOT / "nasa" / "repetition_details.csv")
    assert len(details) == 120
    groups: dict[tuple[str, int], list[int]] = {}
    for row in details:
        m, x = int(row["m"]), int(row["failures"])
        des = next(d for d in exact if d["dataset"] == row["dataset"] and d["cluster_size"] == m)
        assert int(row["clusters"]) == des["clusters"] and int(row["total_windows"]) == des["N"]
        inside = des["iid_gate"][0] <= x <= des["iid_gate"][1]
        assert inside is (row["iid_certified"] == "True"), row
        if not inside:
            assert row["status"] == "BASELINE_FAIL", row
            continue
        attacks = {a["t"]: a for a in des["attacks"]}
        overturned = x in attacks
        assert overturned is (row["status"] == "EXPLICIT_OVERTURN"), row
        if overturned:
            tail = attacks[x]["tail"]
            close(tail[0] / tail[1], float(row["vertex_p"]), 1e-9)
        else:
            assert x in des["unresolved_counts"] and row["status"] == "NO_VIOLATION_FOUND", row
        r4 = des["r4_gate"] is not None and des["r4_gate"][0] <= x <= des["r4_gate"][1]
        g = groups.setdefault((row["dataset"], m), [0, 0, 0, 0])
        g[0] += 1; g[1] += overturned; g[2] += r4; g[3] += overturned and r4
    for row in rows:
        expected = [int(row[c]) for c in ("designs", "r2_attacks", "r4_certificates", "r2_attack_and_r4_certificate")]
        assert groups[(row["dataset"], int(row["cluster_size"]))] == expected, row

    fixed = read_csv(ROOT / "nasa" / "fixed_design_results.csv")
    assert len(fixed) == 4
    for row in fixed:
        close(int(row["observed"]) / int(row["total"]), float(row["rate"]))
        dataset, windows, x = row["case"].split("_")[0].upper(), int(row["windows_per_channel"]), int(row["observed"])
        des = next(d for d in exact if d["dataset"] == dataset and d["cluster_size"] == windows)
        inside = des["iid_gate"][0] <= x <= des["iid_gate"][1]
        assert inside is (row["iid_decision"] == "CERTIFY"), row
        if inside:
            attack = next(a for a in des["attacks"] if a["t"] == x)
            close(round(attack["tail"][0] / attack["tail"][1], 6), float(row["r2_attack_tail"]))
    print("NASA summary: VERIFIED")


if __name__ == "__main__":
    verify_qwen()
    verify_ptbxl()
    verify_nasa()
    print("All compact application summaries: VERIFIED")
