#!/usr/bin/env python3
"""
Deterministic minimality scan at orders 2 and 3 (extends Appendix E, Reviewer nnuq Q3).

    python code/revision2/run_scan.py          # both orders, all CPU cores
    python code/revision2/run_scan.py 3        # one order only

For every N from the randomised N* up to the deterministic gate minus one (primary contract,
Table 1), it solves det_milp.best_det, unchanged, with the solver time limit raised to 600 s.
Solves run in parallel. Results are saved to det_milp_r<order>_scan.json next to this file
every few solves, so the scan can be stopped at any time: running the same command again
continues where it stopped, and retries unfinished solves with a one-hour limit.
At the end it runs check_scan.py on each order.
"""
import os, sys, json, time, subprocess, multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RANGES = {2: (8173, 12222), 3: (7958, 11928)}   # randomised N*, deterministic gate - 1
LIMIT, RETRY_LIMIT = 600, 3600
SAVE_EVERY = 10

_tl = LIMIT

def _init():
    import det_milp
    orig = det_milp.milp
    def milp_with_limit(*a, **k):
        opts = dict(k.get("options") or {})
        opts["time_limit"] = _tl
        k["options"] = opts
        return orig(*a, **k)
    det_milp.milp = milp_with_limit

def _solve(r, N, tl):
    global _tl
    _tl = tl
    import numpy as np
    import det_milp
    t0 = time.time()
    v, ex, st, phi = det_milp.best_det(N, r)
    acc = np.nonzero(phi)[0]
    return r, N, dict(best=None if v is None else float(v),
                      excluded_mass=None if ex is None else float(ex), status=int(st),
                      accept=[int(acc.min()), int(acc.max())] if len(acc) else None,
                      contiguous=bool(len(acc) and acc.max() - acc.min() + 1 == len(acc)),
                      seconds=round(time.time() - t0, 1), time_limit=tl)

def _path(r):
    return os.path.join(HERE, f"det_milp_r{r}_scan.json")

def load(r):
    try:
        with open(_path(r)) as f:
            return {int(k): v for k, v in json.load(f).items()}
    except FileNotFoundError:
        return {}

def save(r, res):
    tmp = _path(r) + ".tmp"
    with open(tmp, "w") as f:
        json.dump({str(k): res[k] for k in sorted(res)}, f)
    os.replace(tmp, _path(r))

def _hms(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m"

def main():
    args = sys.argv[1:]
    ranges = dict(RANGES)
    if "--range" in args:                      # for tests and partial runs
        i = args.index("--range")
        lo, hi = int(args[i + 1]), int(args[i + 2])
        args = args[:i] + args[i + 3:]
        ranges = {r: (lo, hi) for r in RANGES}
    orders = [int(a) for a in args] or [2, 3]
    if not os.path.exists(os.path.join(HERE, "det_milp.py")):
        sys.exit(f"det_milp.py not found in {HERE}")

    results = {r: load(r) for r in orders}
    tasks = []
    for r in orders:
        lo, hi = ranges[r]
        for N in range(lo, hi + 1):
            old = results[r].get(N)
            if old is None:
                tasks.append((r, N, LIMIT))
            elif old["status"] != 0 or old["best"] is None:
                tasks.append((r, N, RETRY_LIMIT))
    tasks.sort(key=lambda t: (-t[0], -t[1]))  # heaviest first: order 3, large N
    total = {r: ranges[r][1] - ranges[r][0] + 1 for r in orders}
    workers = min(61, max(1, (os.cpu_count() or 2) - 1))
    print(f"{len(tasks)} solves to run on {workers} cores "
          + ", ".join(f"order {r}: {total[r] - sum(1 for t in tasks if t[0] == r)}/{total[r]} already done"
                      for r in orders), flush=True)

    t0 = time.time(); done = 0; unsaved = {r: 0 for r in orders}; stopped = False
    ex = None
    try:
        if tasks:
            ctx = multiprocessing.get_context("spawn")
            ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init)
            futs = {ex.submit(_solve, *t): t for t in tasks}
            for f in as_completed(futs):
                try:
                    r, N, rec = f.result()
                except BrokenProcessPool:
                    print("A worker process died. Results so far are saved; run the same command again.", flush=True)
                    stopped = True
                    break
                except Exception as e:
                    print(f"  order {futs[f][0]}, N = {futs[f][1]}: error {e!r}, left for a later run", flush=True)
                    continue
                results[r][N] = rec; done += 1; unsaved[r] += 1
                if rec["best"] is not None and rec["best"] >= 0.75:
                    print(f"  NOTE order {r}, N = {N}: best deterministic retention {rec['best']:.6f} >= 0.75", flush=True)
                if rec["status"] != 0:
                    print(f"  order {r}, N = {N}: solver stopped at the {rec['time_limit']} s limit, will be retried", flush=True)
                if unsaved[r] >= SAVE_EVERY:
                    save(r, results[r]); unsaved[r] = 0
                if done % 25 == 0 or done == len(tasks):
                    el = time.time() - t0
                    eta = el / done * (len(tasks) - done)
                    print(f"{done}/{len(tasks)} solves done, elapsed {_hms(el)}, roughly {_hms(eta)} left", flush=True)
    except KeyboardInterrupt:
        stopped = True
    finally:
        if ex is not None:
            if stopped:
                for p in list((getattr(ex, "_processes", None) or {}).values()):
                    try: p.terminate()
                    except Exception: pass
                ex.shutdown(wait=False, cancel_futures=True)
            else:
                ex.shutdown()
        for r in orders:
            save(r, results[r])
    if stopped:
        print("Stopped. Progress is saved; run the same command again to continue.", flush=True)
        os._exit(1)

    for r in orders:
        lo, hi = ranges[r]
        subprocess.run([sys.executable, os.path.join(HERE, "check_scan.py"), str(r), str(lo), str(hi)])

if __name__ == "__main__":
    main()
