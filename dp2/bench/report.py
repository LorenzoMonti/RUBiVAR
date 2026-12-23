"""
Benchmark report: every scored model under the same protocol (see config, "Benchmark").

  1. held-out fields: mean ± std over seeds; by fold, observing nights and points per
     night on the seed-averaged probabilities; paired field bootstrap of every pair
  2. the same objects (>= C.DEG_MIN_NIGHTS nights) cut to their first n nights, with the
     same bootstrap at each cut
  3. learning curve: fraction of the training rows → held-out RR AUC-PR / bal_acc
  4. control: random split vs held-out fields, the models and the sampling-only trees
"""

import os

import numpy as np
import pandas as pd

import config as C
from bench import degrade, protocol, run

PPN_BINS = [0, 5, 10, 20, 40, np.inf]   # points per night


def _pair(m):
    return f"{m['RR AUC-PR']:.3f} / {m['bal_acc']:.3f}"


def _points_per_night(d):
    per = pd.read_csv(C.PERIODS_CSV, dtype={"diaObjectId": str}).set_index("diaObjectId")
    per = per.reindex(d.ids)
    return (per["n_points"] / per["n_nights"].clip(lower=1)).to_numpy()


def _bootstrap(names, y, probs, fields, cls):
    """Paired field bootstrap of every pair, metric(later in names) - metric(earlier)."""
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res = protocol.field_bootstrap(y, probs[a], probs[b], fields, cls)
            out += [f"     {b} - {a}".ljust(36) + f"{k:<10} {m:+.3f}  95% [{lo:+.3f}, {hi:+.3f}]"
                    for k, (m, lo, hi) in res.items()]
    return out


def report(names, out="report.txt"):
    d = protocol.load()
    rows = np.where(d.lab)[0]
    y, cls = d.y, d.cls
    rr = cls.index(C.POSITIVE_CLASS)
    _, deg_rows, deg_n = degrade.load()
    oof = {n: run.load_oof(n, d, len(deg_rows)) for n in names}
    mean = {n: (np.mean([p for p, _ in o.values()], 0), np.mean([q for _, q in o.values()], 0))
            for n, o in oof.items()}
    lines = [f"Benchmark — {len(rows):,} labelled objects in {len(np.unique(d.fields[rows]))} "
             f"fields, scored on held-out fields", ""]

    # 1. held-out fields
    t = {}
    for n, o in oof.items():
        per_seed = [protocol.metrics(y[rows], p[rows], cls) for p, _ in o.values()]
        t[f"{n} ({len(o)} seeds)"] = {
            k: f"{np.mean([m[k] for m in per_seed]):.3f} ± {np.std([m[k] for m in per_seed]):.3f}"
            for k in per_seed[0]}
    lines += ["1. Held-out fields, mean ± std over seeds", pd.DataFrame(t).T.to_string(), ""]

    ppn = _points_per_night(d)
    edges = list(C.NIGHT_BINS) + [np.inf]
    splits = {
        "fold": [(f"fold {k}", rows[d.folds[rows] == k]) for k in range(C.N_FIELD_FOLDS)],
        "observing nights": [(f"{lo}-{hi - 1:g}" if np.isfinite(hi) else f">={lo}",
                              rows[(d.nights[rows] >= lo) & (d.nights[rows] < hi)])
                             for lo, hi in zip(edges[:-1], edges[1:])],
        "points per night": [(f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}",
                              rows[(ppn[rows] >= lo) & (ppn[rows] < hi)])
                             for lo, hi in zip(PPN_BINS[:-1], PPN_BINS[1:])]}
    for title, groups in splits.items():
        t = {g: {"n": len(r), "RR": int((y[r] == rr).sum()),
                 **{n: _pair(protocol.metrics(y[r], p[r], cls)) for n, (p, _) in mean.items()}}
             for g, r in groups if len(r)}
        lines += [f"   by {title} (RR AUC-PR / bal_acc)", pd.DataFrame(t).T.to_string(), ""]

    if len(names) > 1:
        lines += ["   paired field bootstrap (seed-averaged probabilities):",
                  *_bootstrap(names, y[rows], {n: p[rows] for n, (p, _) in mean.items()},
                              d.fields[rows], cls), ""]

    # 2. first n nights
    base = np.unique(deg_rows)
    t = {"all nights": {n: _pair(protocol.metrics(y[base], p[base], cls))
                        for n, (p, _) in mean.items()}}
    for lev in sorted(C.DEG_LEVELS, reverse=True):
        i = np.where(deg_n == lev)[0]
        t[f"first {lev}"] = {n: _pair(protocol.metrics(y[deg_rows[i]], q[i], cls))
                             for n, (_, q) in mean.items()}
    lines += [f"2. The same {len(base):,} objects (>= {C.DEG_MIN_NIGHTS} nights, "
              f"RR {int((y[base] == rr).sum())}) cut to their first n nights "
              f"(RR AUC-PR / bal_acc)", pd.DataFrame(t).T.to_string(), ""]
    if len(names) > 1:
        for lev in sorted(C.DEG_LEVELS, reverse=True):
            i = np.where(deg_n == lev)[0]
            lines += [f"   paired field bootstrap, first {lev} nights:",
                      *_bootstrap(names, y[deg_rows[i]], {n: q[i] for n, (_, q) in mean.items()},
                                  d.fields[deg_rows[i]], cls), ""]

    # 3. learning curve
    t = {}
    for n in names:
        lc = run.load_lc(n, d)
        for f in sorted(next(iter(lc.values()), {})):
            m = [protocol.metrics(y[rows], s[f][rows], cls) for s in lc.values()]
            t.setdefault(f"{f:.0%}", {})[f"{n} ({len(lc)} seeds)"] = " / ".join(
                f"{np.mean([x[k] for x in m]):.3f} ± {np.std([x[k] for x in m]):.3f}"
                for k in ("RR AUC-PR", "bal_acc"))
    lines += ["3. Learning curve, mean ± std over seeds (RR AUC-PR / bal_acc)",
              pd.DataFrame(t).T.to_string(), ""]

    # 4. random split vs held-out fields
    t = {}
    for n in [*names, "hgb_sampling"]:
        for split in ("fields", "random"):
            ps = run.load_split(n, d, split)
            if ps:
                m = [protocol.metrics(y[rows], p[rows], cls) for p in ps.values()]
                t.setdefault(n, {})[split] = " / ".join(
                    f"{np.mean([x[k] for x in m]):.3f} ± {np.std([x[k] for x in m]):.3f}"
                    for k in ("RR AUC-PR", "bal_acc")) + f" ({len(ps)})"
    if t:
        lines += ["4. Random split vs held-out fields, mean ± std over seeds (RR AUC-PR / "
                  f"bal_acc; chance AUC-PR {(y[rows] == rr).mean():.3f})",
                  pd.DataFrame(t).T.to_string(), ""]

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(C.BENCH_DIR, out), "w") as fh:
        fh.write(text)
