"""BETA-OSM step 1 (2026-12-17, professor item 3): the library's meta-features computed with BETA's OWN code,
beta.metafeatures.compute_metafeatures, the function the query's meta-features come from (query_metafeatures "non_test").
Slices beta-osmmf-sNN; one row per library dataset. kb/osm/build_osm_assets.py turns the rows into library_metafeatures_osm.csv.

Rows per library dataset: exactly the rows its column of the tw36oh matrix was scored on (kb/tw/score_tw.py, embedded unchanged
next to this file): score_tw.load_dataset (beta.data.load_openml with its download fallbacks), rows with a missing label dropped,
at most 5,000 rows by score_tw's stratified sample with seed 0. compute_metafeatures runs on those rows, in that order. Six absolute
counts are taken from the full labelled dataset instead, because the 5,000-row cap would make every large dataset look like 5,000
rows (the query's counts come from its 80% training + validation rows, not from a cap): NumberOfInstances, Dimensionality,
MajorityClassSize, MinorityClassSize, NumberOfMissingValues, NumberOfInstancesWithMissingValues (compute_107's formulas).
Called like experiments/run_rq1.py by the runner notebook: --datasets <ids> --seeds 0 --arms libmf --out <jsonl>.
Row: {"dataset", "seed": 0, "arm": "libmf", "status": ok|error, "meta": {107 columns}, "n_rows", "n_rows_full", "seconds",
"metafeatures_py_sha256", "why" (error)}. A dataset already final in --out is skipped (resume)."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, os.environ.get("BETA_SRC", "/tmp/src"))
DATASET_TIMEOUT_S = 39000
FULL_DATA_COUNTS = ("NumberOfInstances", "Dimensionality", "MajorityClassSize", "MinorityClassSize",
                    "NumberOfMissingValues", "NumberOfInstancesWithMissingValues")
SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def full_counts(X, y) -> dict:
    """The six absolute counts on the full labelled dataset (compute_107's formulas)."""
    n, p = len(X), X.shape[1]
    miss = X.isna()
    cc = y.value_counts()
    return {"NumberOfInstances": n, "Dimensionality": (p + 1) / max(n, 1), "MajorityClassSize": int(cc.max()),
            "MinorityClassSize": int(cc[cc > 0].min()), "NumberOfMissingValues": int(miss.to_numpy().sum()),
            "NumberOfInstancesWithMissingValues": int(miss.any(axis=1).sum())}


def rows_of(dataset_id, loader=None):
    """score_tw.one_dataset's rows: (X_sample, y_sample, X_full, y_full), or a reason string when score_tw skips the dataset."""
    import pandas as pd
    import score_tw as S
    ds = (loader or S.load_dataset)(int(dataset_id))
    X, y = ds.X.reset_index(drop=True), ds.y.reset_index(drop=True)
    keep = y.notna().to_numpy()
    X, y = X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True)
    n_classes = int(y.nunique())
    if n_classes < 2 or (pd.api.types.is_float_dtype(y) and n_classes > 50):
        return f"not classification ({n_classes} distinct targets)"
    Xs, ys = X, y
    if len(X) > S.CAP:
        idx, _ = S._split(len(X), y, S.CAP, S.SAMPLE_SEED)
        Xs, ys = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    return Xs, ys, X, y


def one(dataset_id, q, loader=None):
    import numpy as np
    import beta.metafeatures as M
    t0 = time.time()
    base = {"dataset": int(dataset_id), "seed": 0, "arm": "libmf", "code": SHA,
            "metafeatures_py_sha256": hashlib.sha256(Path(M.__file__).read_bytes()).hexdigest()}
    try:
        got = rows_of(dataset_id, loader)
        if isinstance(got, str):
            q.put({**base, "status": "error", "why": got}); return
        Xs, ys, X, y = got
        meta = {k: (None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v))
                for k, v in M.compute_metafeatures(Xs, ys).items()}
        meta.update({k: float(v) for k, v in full_counts(X, y).items()})
        q.put({**base, "status": "ok", "n_rows": len(Xs), "n_rows_full": len(X), "n_features": int(X.shape[1]),
               "seconds": round(time.time() - t0, 1), "meta": meta})
    except Exception as e:  # noqa: BLE001
        q.put({**base, "status": "error", "why": f"{type(e).__name__}: {str(e)[:300]}", "seconds": round(time.time() - t0, 1)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--arms", nargs="+", default=["libmf"])
    ap.add_argument("--out", required=True)
    for ignored in ("--metric", "--data-dir", "--splits-dir", "--time-limit"):
        ap.add_argument(ignored, default=None)
    ap.add_argument("--predictions", action="store_true")
    ap.add_argument("--set", action="append")
    a = ap.parse_args(argv)
    assert a.seeds == [0] and a.arms == ["libmf"], (a.seeds, a.arms)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["dataset"] for l in out.read_text().splitlines() if l.strip()
                and json.loads(l).get("status") in ("ok", "error")}
    todo = [d for d in a.datasets if d not in done]
    print(f"{len(a.datasets)} library datasets in this slice, {len(done)} already final, {len(todo)} to go", flush=True)
    ctx = mp.get_context("spawn")
    for k, d in enumerate(todo, 1):
        q = ctx.Queue()
        p = ctx.Process(target=one, args=(d, q))
        p.start()
        p.join(DATASET_TIMEOUT_S)
        if p.is_alive():
            p.kill(); p.join()
            row = {"dataset": d, "seed": 0, "arm": "libmf", "status": "error", "why": f"over {DATASET_TIMEOUT_S} s", "code": SHA}
        else:
            try:
                row = q.get(timeout=30)
            except Exception:  # noqa: BLE001
                row = {"dataset": d, "seed": 0, "arm": "libmf", "status": "error", "why": f"child exit {p.exitcode}", "code": SHA}
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{k}/{len(todo)}] {d} {row['status']} {row.get('why', '')} {row.get('seconds', '')}s", flush=True)


if __name__ == "__main__":
    main()
