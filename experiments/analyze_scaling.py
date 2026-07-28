"""Aggregate exp04 runs: fit #frequency clusters vs log|G|, and summarise the
attention ablations per (n, k).

Wei et al. 2026 report that the number of distinct representations a network uses
grows like a + b*log(n) (their transformer fit: a=1.79, b=0.726, R^2=0.993). This
tests the same claim on our 1-layer transformer over cyclic groups.

Usage:
    python experiments/analyze_scaling.py results/exp04_k2.json results/exp04_k3.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np


def fit_log(ns, ys):
    """Least-squares fit y = a + b*log(n); returns (a, b, R^2)."""
    x = np.log(np.asarray(ns, dtype=float))
    y = np.asarray(ys, dtype=float)
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return a, b, r2


def main(paths):
    runs = []
    for p in paths:
        runs.extend(json.load(open(p)))

    by_k = defaultdict(list)
    for r in runs:
        by_k[r["k"]].append(r)

    for k in sorted(by_k):
        rs = by_k[k]
        print(f"\n{'='*78}\nk = {k}   ({len(rs)} runs)\n{'='*78}")
        hdr = (f"{'group':>6} {'n':>4} {'acc':>8} {'clusters':>18} "
               f"{'logit-comp':>16} {'unif-attn':>18} {'attn-del':>9} {'steps':>8}")
        print(hdr)
        groups = sorted({(r["n"], r["group"]) for r in rs})
        for n, g in groups:
            sel = [r for r in rs if r["n"] == n]
            def ms(key):
                v = np.array([r[key] for r in sel], dtype=float)
                return v.mean(), v.std()
            acc = ms("final_test_acc"); cl = ms("n_freq_clusters")
            lc = ms("logit_composition_power"); ua = ms("acc_uniform_attn")
            ad = ms("acc_attn_deleted"); st = ms("steps_run")
            print(f"{g:>6} {n:>4} {acc[0]:>7.2%} {cl[0]:>10.2f}±{cl[1]:<6.2f} "
                  f"{lc[0]:>9.3f}±{lc[1]:<5.3f} {ua[0]:>11.2%}±{ua[1]:<5.2%} "
                  f"{ad[0]:>8.2%} {st[0]:>8.0f}")

        ns = [r["n"] for r in rs]
        cls = [r["n_freq_clusters"] for r in rs]
        a, b, r2 = fit_log(ns, cls)
        print(f"\n  clusters ~ a + b*log(n), per run:  a={a:.3f}  b={b:.3f}  R^2={r2:.3f}")

        # Wei et al. fit per-group means, so report that too for comparability.
        uniq = sorted({r["n"] for r in rs})
        mean_cls = [np.mean([r["n_freq_clusters"] for r in rs if r["n"] == n]) for n in uniq]
        am, bm, r2m = fit_log(uniq, mean_cls)
        print(f"  clusters ~ a + b*log(n), per-n means: a={am:.3f}  b={bm:.3f}  R^2={r2m:.3f}"
              f"   (Wei et al. transformer: a=1.79, b=0.726, R^2=0.993)")

        # solved-only, since an unsolved model's clusters mean nothing
        ok = [r for r in rs if r["final_test_acc"] >= 0.999]
        if len(ok) >= 3 and len(ok) < len(rs):
            a2, b2, r22 = fit_log([r["n"] for r in ok], [r["n_freq_clusters"] for r in ok])
            print(f"  solved only (n={len(ok)}):  a={a2:.3f}  b={b2:.3f}  R^2={r22:.3f}")

        uas = np.array([r["acc_uniform_attn"] for r in rs])
        cs = np.array([r["n_freq_clusters"] for r in rs], dtype=float)
        st = np.array([r["steps_run"] for r in rs], dtype=float)
        logn = np.log(ns)

        def corr(a, b):
            return np.corrcoef(a, b)[0, 1] if a.std() > 1e-9 and b.std() > 1e-9 else float("nan")

        print(f"\n  corr(#clusters,  log n)      = {corr(cs, logn):+.3f}")
        print(f"  corr(#clusters,  steps_run)  = {corr(cs, st):+.3f}   <- weight-decay pruning confound")
        print(f"  corr(steps_run,  log n)      = {corr(st, logn):+.3f}   <- (zero under --no-early-stop)")
        if uas.std() > 1e-6:
            print(f"  corr(unif-attn,  #clusters)  = {corr(uas, cs):+.3f}")
            print(f"  corr(unif-attn,  log n)      = {corr(uas, logn):+.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
