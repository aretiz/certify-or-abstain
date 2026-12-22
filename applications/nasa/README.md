# NASA SMAP/MSL telemetry audit

The raw telemetry arrays are public and are not duplicated here. The scripts
freeze the protocol, prepare channel-level window counts, run the repeated
subsampling campaign, and construct explicit moment-matching attacks.

Public source: `https://github.com/khundman/telemanom`.

The compact result files provide the four fixed designs shown in the paper and
the grouped totals behind the 81/93 statement. `run_repeated_frontier.py`
regenerates the design-level campaign after the public telemetry data have been
prepared. An `EXPLICIT_ATTACK` is a checkable counterexample; a failed search is
always recorded as unresolved.

The historical `run_window_campaign.py` is included for end-to-end public-data
preprocessing and diagnostic bootstrap analyses. The exact attack campaign is
implemented by `run_repeated_frontier.py` together with
`dependence_frontier.py` and `prepare_cluster_counts.py`.

The four fixed count decisions can be recomputed from this directory with:

```bash
python ../validate_count_cases.py --cases fixed_design_results.csv --orders 2 4 \
  --p-lower 0.025 --p-upper 0.075 --alpha 0.01 \
  --output-dir fixed_design_count_audit
```

## Exact design-level certificates

Whether a design certifies under independence or at order four, and whether a
cluster law overturns it, depends only on the number of channels, the windows
per channel and the observed count. `certs/nasa_designs.json` records, for
each of the six (channels, m) combinations, the exact independence gate, the
exact order-4 gate, and, for every count that is overturned, a channel-count
law on at most three points whose mean and second factorial moment match
Bernoulli(L) or Bernoulli(U) windows with zero within-channel correlation,
together with the exact tail of the aggregate count. `code/verify.py` checks
all of them in rational arithmetic. Counts with no overturning vertex are
listed as unresolved and are never reported as certified. The grouped totals
in `order_frontier_by_group.csv` agree with these sets.

Protocol summary: for each channel, a ridge AR(8) model (penalty 1e-4) is
fitted to the first 40% of the standardised nominal training series; the
innovation score is the absolute one-step error divided by the fitting
residual scale, and the rolling score is its trailing maximum over 8 steps.
The threshold is the pooled 95% quantile of scores on the 40-70% segment of all
channels of a spacecraft; audited windows come from the final 30%.

`repetition_details.csv` lists all 120 designs of the repeated campaign (dataset, score, m, seed,
observed count, independence p-value, best vertex p-value, status). The checker
`../verify_application_summaries.py` confirms, for every design, that its independence decision,
its status (EXPLICIT_OVERTURN or NO_VIOLATION_FOUND) and its vertex p-value follow from the exact
sets in `certs/nasa_designs.json`, and it recomputes the grouped totals of
`order_frontier_by_group.csv` (93 / 81 / 34 / 27), including the order-4 counts.
