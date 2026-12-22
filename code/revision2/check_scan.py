#!/usr/bin/env python3
"""Check a completed deterministic mixed-integer scan (det_milp.py) for one order.

    python3 check_scan.py 2 8173 12222
    python3 check_scan.py 3 7958 11928

Reads every det_milp_r<order>_*.json in this folder and reports
  * values of N in [lo, hi] that are missing (not yet run),
  * values where the solver did not finish (status != 0, e.g. the time limit), to rerun,
  * values whose best retention is >= 0.75 (a candidate smaller deterministic design,
    or a tolerance artefact such as N = 11928 at order 3, see Appendix E).
If all three lists are empty, no deterministic rule valid at L and U reaches 0.75 for any
N in [lo, hi], so the reported gate at hi + 1 is minimal over all deterministic rules
(numerically, as for order four).
"""
import glob, json, os, sys

r, lo, hi = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
here = os.path.dirname(os.path.abspath(__file__))
res = {}
for f in sorted(glob.glob(os.path.join(here, f"det_milp_r{r}_*.json"))):
    for k, v in json.load(open(f)).items():
        n = int(k)
        if lo <= n <= hi and (n not in res or v["status"] == 0):
            res[n] = v

missing = [n for n in range(lo, hi + 1) if n not in res]
unfinished = sorted(n for n, v in res.items() if v["status"] != 0 or v["best"] is None)
high = sorted(n for n, v in res.items()
              if v["status"] == 0 and v["best"] is not None and v["best"] >= 0.75)

print(f"order {r}: N from {lo} to {hi}, {len(res)} of {hi - lo + 1} values found")
print(f"  missing:            {len(missing)}" + (f"  e.g. {missing[:10]}" if missing else ""))
print(f"  not finished:       {len(unfinished)}" + (f"  rerun {unfinished[:20]}" if unfinished else ""))
print(f"  retention >= 0.75:  {len(high)}" +
      (f"  {[(n, round(res[n]['best'], 6)) for n in high]}" if high else ""))
if res:
    best = max((v["best"] for v in res.values() if v["best"] is not None), default=None)
    print(f"  largest retention found: {best:.6f}")
if not missing and not unfinished and not high:
    print(f"  OK: the gate at N = {hi + 1} is minimal over all deterministic rules (numerically)")
