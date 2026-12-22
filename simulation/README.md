# Simulation of clustered procedures (Appendix G)

`python3 sim_clustered.py` (numpy and scipy, about five minutes on one core) regenerates
`sim_results.json` with seed 20260925: 4,000 replications per setting, 400 bootstrap resamples.
For each setting it reports the certification rate at p = U and p = L and the retention at p0 = 0.05 of
exact TOST on all units, cluster-t TOST, the design-effect TOST, the cluster bootstrap percentile interval,
the Bernstein audit of Proposition 3 at the true cap and at kappa = 1, and exact TOST on one prespecified
unit per cluster. The Monte Carlo standard error of a rate near 0.01 is about 0.0016.

`wild_cluster_bootstrap_sim.py` (restricted wild cluster bootstrap, Webb weights, 399 draws, seed 20260927) and
`betting_cluster_audit.py` (testing-by-betting on cluster rates with growth-rate-adaptive bets, seed 20260926)
add two columns to Table 12 on separate draws of the same designs; `betting_results.json` also reports betting
retention with 300 to 600 clusters. The empirical-Bernstein rows come from
`applications/clustered/empirical_bernstein_cluster_baseline.py --simulate`.
