"""Per-seed accuracy and W/T/L of a BETA arm against AutoGluon Default, OHE and one-hot (30 datasets per seed), from raw rows only.
Run from the osm/ folder:  python code/per_seed_wtl.py osm     (reads results/osm_runs.jsonl)
                           python code/per_seed_wtl.py odf     (reads results/odf_runs.jsonl)
Baselines = oh_runs.csv, variant OHE: columns final (OHE), autogluon (Default), onehot, same split per (dataset, seed). Tie = equal at 3 decimals.
CI 95% = t(0.975, df 4) * sd / sqrt(5) over the 5 per-seed means (the sheet's rule, r1_prof/first_tab_ci.py)."""
import csv, glob, json, statistics as st, sys
from scipy.stats import t
arm = sys.argv[1] if len(sys.argv) > 1 else "osm"
a = {}
for f in glob.glob(f"results/{arm}_runs.jsonl"):
    for l in open(f):
        l = l.strip()
        if l:
            r = json.loads(l)
            if r.get("status") == "ok": a[(r["dataset"], r["seed"])] = r
o = {}
for r in csv.DictReader(open("baselines/oh_runs.csv", encoding="utf-8-sig")):
    if r["variant"] == "OHE": o[(int(r["dataset"]), int(r["seed"]))] = (float(r["final"]), float(r["autogluon"]), float(r["onehot"]))
ds = sorted({d for d, _ in o}); seeds = range(5)
have = {(d, s) for d in ds for s in seeds if (d, s) in a}
print(f"arm {arm}: {len(have)}/150 runs, {len({d for d, _ in have})}/30 datasets")
def wtl(x, y):
    w = sum(round(p, 3) > round(q, 3) for p, q in zip(x, y)); l = sum(round(p, 3) < round(q, 3) for p, q in zip(x, y)); return f"{w} / {len(x) - w - l} / {l}"
print("seed | arm | AutoGluon | OHE | one-hot | W/T/L vs AG | vs OHE | vs one-hot | datasets")
means = {k: [] for k in ("arm", "ag", "ohe", "oh")}
for s in seeds:
    D = [d for d in ds if (d, s) in have]
    if not D: continue
    x = [a[(d, s)]["accuracy"] for d in D]; ag = [o[(d, s)][1] for d in D]; oe = [o[(d, s)][0] for d in D]; oh = [o[(d, s)][2] for d in D]
    for k, v in zip(means, (x, ag, oe, oh)): means[k].append(st.mean(v))
    print(f"{s} | {st.mean(x):.4f} | {st.mean(ag):.4f} | {st.mean(oe):.4f} | {st.mean(oh):.4f} | {wtl(x, ag)} | {wtl(x, oe)} | {wtl(x, oh)} | {len(D)}")
if len(means["arm"]) == 5:
    for k, v in means.items(): print(f"mean over seeds {k}: {st.mean(v):.4f} +- {t.ppf(.975, 4) * st.stdev(v) / 5 ** .5:.4f}")
