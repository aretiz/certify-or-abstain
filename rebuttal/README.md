# Rebuttal extension: worst-case retention

This folder answers Reviewer nnuq (weakness, Q1) and Reviewer kDRG (Q2). The paper
requires retention under the nominal independent model. Here retention is required in
the worst case over every r-wise independent law with marginal p0, and the minimum
sample size is certified exactly in both directions, in the same way as Theorem 2.

Nothing in `../code` is modified. This folder only imports its helpers.

## Result (primary contract: L = 0.025, U = 0.075, p0 = 0.05, alpha = 0.01, rho = 0.75)

| Independence | Nominal retention (paper) | Worst-case retention (this folder) |
|---|---|---|
| full | 936 | 936 |
| five-wise | 1,498 | 1,697 or 1,698 (lower certificate at 1,696, upper at 1,698) |
| four-wise | 1,518 | 1,716 |
| three-wise | 7,958 | 8,323 |
| pairwise | 8,173 | 8,590 |

Under full independence the class contains only the binomial law, so the two notions coincide.

## Why the paper's machinery applies unchanged

* **Duality.** min over w in Pi_r(p0) of E_w phi(T) equals
  max { sum_s d_s p0^s : sum_s d_s (x)_s/(N)_s <= phi(x) for all x }.
  Worst-case retention is certified by one polynomial lying below phi, checked at the
  single rate p0, so no interval cover is needed on that side.
* **Symmetrisation (Lemma 1).** For any rule psi on the binary vector and any P in L_r(p0),
  the symmetrised rule satisfies E_P phi(T) = E_Pbar psi >= inf_Q E_Q psi, because L_r(p0)
  is convex and permutation invariant. Symmetrising never lowers worst-case retention, so
  count rules remain optimal.
* **Monotonicity (Theorem 1(c)).** Discarding a uniformly chosen coordinate maps L_r(p0) on
  N+1 coordinates into L_r(p0) on N coordinates, so worst-case retention is not lowered.
  A lower certificate at N-1 therefore excludes every smaller N.

## Certificates

* `certs/<contract>_r<order>_wc_lower_N<N>.json`: exact law v in Pi_r(p0), exact boundary
  laws and multipliers with alpha * sum(lam) + sum_x (v(x) - sum_k lam_k w_k(x))_+ < 0.75.
* `certs/<contract>_r<order>_wc_upper_N<N>.json`: rule phi, the paper's complete-null cover
  by dominating polynomials, and the lower polynomial d certifying worst-case retention.

## Reproduce and verify

    python3 rebuttal/verify_wc.py                            # exact, standard library only
    python3 rebuttal/wc_certify.py baseline 4 1690 1740      # regenerate (scipy, HiGHS)
    python3 rebuttal/wc_certify.py baseline 5 1690 1720      # order five

The verifier reuses the exact checks of `../code/verify.py` for validity and adds the
worst-case retention check. It rejects altered certificates.

At order five the optimal rule accepts with small probability at counts close to 0 and N. The
certifier therefore imposes validity at q = 0 and q = 1 (phi(0), phi(N) <= alpha), scans null
rates close to 0 and 1 in its cutting plane, and starts the interval cover without the Markov
piece when the rule accepts below r. The upper certificate closed at N = 1,698 but not at 1,697,
so the order-five requirement is 1,697 or 1,698.
