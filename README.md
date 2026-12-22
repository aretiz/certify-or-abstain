# Certify or Abstain: Auditing Thresholded Decisions Under Dependence

**ICLR 2027**

[Michaela Areti Zervou](https://github.com/aretiz), Grigorios Tsagkatakis, Panagiotis Tsakalides

Foundation for Research and Technology-Hellas (FORTH) · University of Crete

[Paper (OpenReview)](https://openreview.net/forum?id=aI4Dxf0xSG)

This repository contains the implementation, exact rational certificates, and compact experimental artifacts accompanying our paper. We study when a fixed operating-rate claim can be certified under limited independence or clustered dependence, and when an audit must abstain. The exact certificates can be checked independently of the numerical solvers used to construct them.

## Quick start

Use Python 3.11 or newer. From the repository root, run:

```bash
python verify_all.py
```

The verifier uses the Python standard library and does not require datasets, trained models, or numerical solvers. To check the integrity of the distributed files separately, run `sha256sum -c SHA256SUMS` in a compatible shell (e.g., Git Bash on Windows). To reproduce numerical searches and plots, install NumPy, SciPy (with HiGHS support), and Matplotlib; application-specific requirements are documented in the corresponding directories. Regeneration may overwrite released outputs, so work in a separate copy.

## Repository structure

- `certs/`: exact nominal-retention certificates, deterministic gates, and application certificates.
- `rebuttal/`: worst-case retention certificates, construction code, and verifier.
- `witnesses/`: exact counterexamples for interior null rates.
- `code/`: algorithms, certificate construction, verification, plotting, and numerical scans.
- `results/`: compact numerical search outputs.
- `applications/`: PTB-XL, NASA telemetry, Qwen/GSM8K, and clustered-data analyses.
- `baselines/`, `simulation/`: comparison methods and simulation experiments.
- `verify_all.py`, `SHA256SUMS`: verification entry point and integrity manifest, respectively.

## Primary contract: sample complexity

For L = 0.025, U = 0.075, p0 = 0.05, alpha = 0.01, and rho = 0.75:

| Independence assumption | Nominal retention (randomised) | Worst-case retention (randomised) | Deterministic gate |
|---|---:|---:|---:|
| Full independence | 936 | 936 | 943 |
| Five-wise | 1,498 | 1,697 or 1,698 | 1,977 |
| Four-wise | 1,518 | 1,716 | 1,996 |
| Three-wise | 7,958 | 8,323 | 11,929 |
| Pairwise | 8,173 | 8,590 | 12,223 |

The deterministic gates are certified valid; minimality for the primary contract at orders two through five is numerical. The order-five worst-case randomised sample size is bracketed, not resolved exactly.

## Citation

```bibtex
@inproceedings{zervou2027certify,
  title     = {Certify or Abstain: Auditing Thresholded Decisions Under Dependence},
  author    = {Zervou, Michaela Areti and Tsagkatakis, Grigorios and Tsakalides, Panagiotis},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=aI4Dxf0xSG}
}
```

## Where each claim is checked

| Paper item | Files | Check |
|---|---|---|
| Theorem 2, Table 1 (randomised), Figure 1, Table 4 | `certs/<contract>_r<order>_{lower,upper}_N*.json` | `code/verify.py` (exact) |
| Table 1 (deterministic gates), Proposition 5 | `certs/deterministic_gates.json` | `code/verify.py` (exact) |
| Theorem 3 (integer support) | even-order upper certificates | `code/verify.py --integers` |
| Table 8 | `witnesses/*.json` | `code/verify.py` (exact) |
| Table 2 | `certs/baselines_n943.json` | `code/verify.py` (exact) |
| Table 5 (one-sided moment gates) | `baselines/fair_moment_baselines_v1/` | exact rational bounds, rerun script |
| Tables 3 and 9 (robust p-values, robustness orders) | `certs/applications_pvalues.json` | `code/verify.py` (exact) |
| Table 10 (NASA designs, 120 campaign designs) | `certs/nasa_designs.json`, `applications/nasa/` | `code/verify.py`, `applications/verify_application_summaries.py` |
| Proposition 3, Table 11 (Bernstein, moment LP, clustered TOST, bootstrap) | `applications/clustered/` | rerun scripts (floating point) |
| Appendix G, Table 13 (simulation) | `simulation/` | rerun script (Monte Carlo) |
| Figure 2 (certified randomised rules, Appendix A.5) | `certs/baseline_r{2,3,4,5}_upper_N*.json` | `code/make_randomised_rule_figure.py --cert-dir certs` |
| Empirical-Bernstein baseline (Appendices F.4 and G) | `applications/clustered/` | rerun `empirical_bernstein_cluster_baseline.py` |
| Table 12 (random-effects clusters), Qwen 645-prompt bound | `code/revision2/kappa.py`, `kappa2.py`, `q3.py`, `results/random_effects_requirements.json` | floating point |
| Qwen with beta-binomial validity only (empty gate, count-rule retention at most 0.062, one-sided 0.24) | `code/revision2/qwen_beta_binomial.py`, `results/qwen_beta_binomial.json` | floating point |
| Deterministic optimality over all 0/1 rules (Appendix E) | `code/revision2/det_milp.py`, `results/det_milp_*.json` | mixed-integer program (HiGHS), floating point |
| Table 6 (scaling grid) | `results/scaling*.json`, `code/revision/scaling*.py` | floating point |
| Worst-case retention sample sizes (Table 1, Appendix A.7) | `rebuttal/certs/*.json`, `rebuttal/wc_certify.py` | `rebuttal/verify_wc.py` (exact) |
| Deterministic minimality at orders 2 and 3 (Appendix E) | `code/revision2/run_scan.py`, `check_scan.py`, `order3_exact_check.py`, `order3_exact_check.json` | mixed-integer programs (HiGHS), floating point; exact laws for the two order-3 candidates |
| Corrected order-5 gates, primary and narrow contracts (Table 1) | `certs/deterministic_gates_order5.json`, `code/revision2/order5_gates.py`, `order5_gates.json`, `make_order5_gate_certs.py` | `code/verify.py` (exact) |
| Order-5 deterministic scan, primary contract (Appendix E) | `code/revision2/det_milp_r5_scan.json`, `exact_check_flagged.py`, `exact_check_r5.json` | mixed-integer programs (HiGHS), floating point; exact bounds for the flagged sizes |

`python3 verify_all.py` runs the bundled exact certificate checks (including worst-case retention) and application consistency checks. It does not rerun the full numerical MILP searches or check the SHA256 manifest. The integrity command is separate.

## Worst-case retention and deterministic gate searches

**Worst-case retention.** `rebuttal/` certifies the minimum sample sizes when retention 0.75 must hold
under every r-wise independent law with marginal p0, not only under independence. For the primary
contract they are 1,716 (four-wise), 8,323 (three-wise) and 8,590 (pairwise), against 1,518, 7,958
and 8,173 with nominal retention, and 1,697 or 1,698 at order five (lower certificate at 1,696,
upper at 1,698), against 1,498. Orders two to four have matching exact lower certificates at N-1 and complete-null upper certificates at N; order five has the bracket stated above. Each upper certificate includes a polynomial lying below the rule that certifies its worst-case retention. See `rebuttal/README.md`.

    python3 rebuttal/verify_wc.py                 # exact, standard library only; also run by verify_all.py

**Deterministic minimality at orders two and three.** `code/revision2/run_scan.py` solves the
mixed-integer program of `det_milp.py` (unchanged) at every N from the randomised N* to the reported
gate minus one: 4,050 programs at order two and 3,971 at order three, each with a 600-second limit.
It writes `det_milp_r2_scan.json` and `det_milp_r3_scan.json`, can be stopped and resumed, and
`check_scan.py` summarises them. The full order-two and order-three scan logs are not included in this distribution; the scripts to regenerate them, point checks, and the order-three exact witnesses are included. The following numerical scan results are reported in the paper. At order two no rule reaches retention 0.75 (largest 0.74988). At
order three only N = 11,927 and 11,928 exceed 0.75, both with the interval {483,...,612}.
`order3_exact_check.py` finds, in exact rational arithmetic, a law in Pi_3(U) supported on
{612, 897, 898, N} that puts mass 0.0100053 (N = 11,927) and 0.0100007 (N = 11,928) on the count
612, so every valid rule must reject 612. With that count excluded the optimum is 0.738995 and
0.738308 (`order3_exact_check.json`).

    python3 code/revision2/run_scan.py 2 3        # several hours; uses multiple cores
    python3 code/revision2/check_scan.py 2 8173 12222
    python3 code/revision2/check_scan.py 3 7958 11928
    python3 code/revision2/order3_exact_check.py 11927 11928

**Order five: corrected deterministic gates.** The original gate search (`code/revision/det.py`,
function `W`) evaluates half-line errors with a floating-point dual linear program. At order five
that dual overstates the error at L by about 30% (0.011464 against the exact 0.008754 for T >= 75
at N = 1,977), so the order-five gates of Table 1 were valid but not minimal. Order four is not
affected. `order5_gates.py` repeats the search with errors from the primal program, at every N from
93% of the previous value, and certifies the result exactly. The primary gate moves from N = 1,993
to N = 1,977 ({75,...,105}, retention 0.751720) and the narrow-region gate from 2,996 to 2,980
({123,...,157}, retention 0.753191). The gates for alpha = 0.05 and the wide region are unchanged.
`make_order5_gate_certs.py` writes `certs/deterministic_gates_order5.json`, which `code/verify.py`
checks like the other gates. For the primary contract, `det_milp_r5_scan.json` holds the
mixed-integer scan of every N from 1,713 to 1,992. Together with `results/det_milp_r5_1498_1775_partial.json` (the earlier scan), it covers every N below the gate. Only N = 1,977 and 1,978 exceed retention 0.75, both with {75,...,105}, and
`exact_check_flagged.py 5 1977 1978` confirms in exact arithmetic that this interval is valid at
both boundaries (`exact_check_r5.json`).

    python3 code/revision2/order5_gates.py        # about 3 minutes on 2 cores
    python3 code/revision2/make_order5_gate_certs.py
    python3 code/verify.py certs/deterministic_gates_order5.json
    python3 code/revision2/exact_check_flagged.py 5 1977 1978

## Verify everything (standard library only, no solver)

    sha256sum -c SHA256SUMS                      # integrity of the released files
    python3 verify_all.py                        # bundled certificates, witnesses, integer extension, application tables

or step by step:

    python3 code/verify.py certs/*.json witnesses/*.json
    python3 code/verify.py --integers certs/*_r2_upper_*.json certs/*_r4_upper_*.json
    python3 rebuttal/verify_wc.py                # worst-case retention
    python3 applications/verify_application_summaries.py

Every lower certificate prints `LOWER ... VERIFIED` with its exact bound (< 0.75).
Every upper certificate prints `UPPER ... VERIFIED` with its exact retention (>= 0.75)
and the largest certified error (<= alpha). The headline pair

    python3 code/verify.py certs/baseline_r4_lower_N1517.json certs/baseline_r4_upper_N1518.json

proves N*_4 = 1518 for [L,U] = [0.025,0.075], p0 = 0.05, alpha = 0.01, rho = 0.75
(together with Theorem 1(c), sample augmentation). It runs in under a second.

File names: `<contract>_r<order>_<lower|upper>_N<N>.json`, with contracts
`baseline` ([0.025,0.075], alpha 0.01), `alpha05` ([0.025,0.075], alpha 0.05),
`narrow` ([0.03,0.07], alpha 0.01), `wide` ([0.02,0.08], alpha 0.01); p0 = 0.05 and
rho = 0.75 throughout.

`witnesses/*.json` are the counterexamples of Table 8: rules whose boundary errors are
certified <= alpha by exact dual polynomials, with exact interior-null laws under which
their error exceeds alpha. At N = 1518: the solver's LP-vertex rule (4.5x and 10.8x alpha)
and the maximal rule min(1, pi_L, pi_U) (22.1x and 69.4x alpha). At alpha = 0.05, N = 774:
the minimal-mass boundary rule (2.3x and 2.7x alpha).

## Deterministic gates and application p-values

    python3 code/verify.py certs/deterministic_gates.json      # original gates
    python3 code/verify.py certs/deterministic_gates_order5.json # corrected order-5 gates in Table 1
    python3 code/verify.py certs/baselines_n943.json           # Table 2: TOST and Clopper-Pearson boundary sizes
    python3 code/verify.py certs/applications_pvalues.json     # Tables 3 and 9: robust p-values, robustness orders
    python3 code/verify.py certs/nasa_designs.json             # Table 10: NASA independence gates, order-4 gates, cluster attacks

Each deterministic gate is certified valid (exact dual polynomials for both half-line p-values at its
endpoints, Proposition 5) and its nominal retention is computed exactly. Each application record is a
robust one-sided p-value at one order: an exact dual polynomial (upper bound) and, where available, an
exact moment-matched law (lower bound). A decision is CERTIFY when both upper bounds are <= alpha and
ABSTAIN when some lower bound exceeds alpha. Scripts in code/revision/ regenerate these files
(det_scan.py, gate_certs.py, rorder2.py, app_certs.py), the alpha-scaling grid (scaling*.py) and the
in-region search for interior failures (inregion2.py), and the NASA design-level certificates
(nasa_c2.py, nasa_r4gate.py, nasa_certs.py, run in that order). Raw outputs are in results/.

`certs/nasa_designs.json`: for each spacecraft (22 MSL or 42 SMAP channels) and m = 30, 40, 50 windows
per channel, the exact independence (TOST) gate, the exact order-4 gate with certificates at its
endpoints, and for every overturned count an exact law with independent channels whose channel count
has at most three support points and matches Bernoulli(L) or Bernoulli(U) windows with zero
within-channel correlation. The verifier recomputes the aggregate tail by exact convolution.

## Applications (public data)

`applications/` holds the data pipelines and compact results: `ptbxl/` (PTB-XL referral audit),
`nasa/` (SMAP/MSL telemetry: protocol, repeated stratified subsampling, attack search) and
`qwen/` (GSM8K generations with Qwen2.5-32B-Instruct: prompt selection, generation, scoring,
failure-count histogram). Raw datasets, model weights and transcripts are not redistributed; each
README names the public source. `python3 applications/verify_application_summaries.py` checks that
the compact tables reproduce the reported totals and agree with the exact certificates.

## Reproduce the search (needs numpy, scipy with HiGHS)

    python3 code/find_N.py r4 r5 r3 r2          # boundary-only sample sizes
    python3 code/run_full.py baseline:4          # certificates for one cell
    python3 code/sec3_exact.py                   # boundary-only rules and interior scans
    python3 code/sec5_gate.py; python3 code/sec5_scan.py   # one-sided gate, N = 1996
    cd code && python3 figure_data.py && mkdir -p figs_out && python3 make_figures.py && cd ..   # Figures 1, 2, 3
    python3 code/export_witnesses.py             # Table 8 witnesses as exact JSON
    python3 code/export_maxrule.py               # Table 8, maximal-rule witness
    python3 code/baselines.py                    # standard tests at N = 1518 (Table 2 itself is certified in certs/baselines_n943.json)
    python3 code/zdemo.py; python3 code/zdemo2.py   # Appendix: odd-order advantage vs admissible range

- `momentlp.py`: the moment programme W_r(phi, q) and its dual polynomial.
- `dual_embed.py`: optimal randomised rule robust over a finite set of null rates (inner sup dualised).
- `fullnull.py`: cutting planes over interior null rates.
- `certify.py`: construction of lower and upper certificates in exact arithmetic.
- `verify.py`: stand-alone verifier.

## Positive dependence and clustered practice

    cd applications/clustered
    python3 cluster_bernstein_bounds.py --output-dir outputs/cluster_bernstein_bounds
    python3 moment_lp_caps.py                      # writes outputs/moment_lp_caps.json
    python3 empirical_bernstein_cluster_baseline.py --simulate --output-dir outputs/empirical_bernstein \
        --case ptbxl_pooled_10_positions_secondary=inputs/ptbxl_patient_counts.csv --case qwen32b_gsm8k=inputs/qwen_prompt_counts.csv --case smap_abs_m30=inputs/nasa/smap__abs_ar_innovation__m30.csv \
        --case smap_rolling_m30=inputs/nasa/smap__rolling_max_8__m30.csv --case msl_abs_m30=inputs/nasa/msl__abs_ar_innovation__m30.csv \
        --case msl_rolling_m30=inputs/nasa/msl__rolling_max_8__m30.csv
    python3 clustered_practice_comparison.py --nasa-dir inputs/nasa --qwen inputs/qwen_prompt_counts.csv \
        --ptb inputs/ptbxl_patient_counts.csv --output-dir outputs/clustered_practice

`inputs/` holds the per-channel counts of the four fixed NASA designs, the per-prompt Qwen counts, and the
per-patient pooled PTB-XL counts (1,877 patients, ten windows each, produced by `applications/ptbxl/run_referral_audit.py`). The Bernstein script needs no input file. `outputs/empirical_bernstein/*_reported.csv` are the values reported in the paper and match the regenerated files. Cluster-t intervals are asymptotic and the
bootstrap (50,000 resamples, seed 20260925 plus the case index) is descriptive.

## Simulation (Appendix G)

    cd simulation && python3 sim_clustered.py      # about five minutes, writes sim_results.json

## One-sided moment baselines (Table 5)

    cd baselines/fair_moment_baselines_v1 && python3 fair_moment_baselines.py   # about 30 seconds
