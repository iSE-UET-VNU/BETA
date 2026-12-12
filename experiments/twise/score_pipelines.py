"""Score the t-wise reference pipelines (assets/twise/tw3n.json: 180 pipelines in 5 blocks of 36) on library datasets with
BETA's own scorer, beta.evaluate.autogluon_score: the pipeline fitted on the fit rows only, AutoGluon best_quality with
IdentityFeatureGenerator for --time-limit seconds, accuracy on the score rows; macro-F1 from the same predictions.
Data handling: beta.data.load_openml (with the download fallbacks of load_dataset), rows with a missing label dropped, at most
5,000 rows (stratified sample, seed 0), 75/25 stratified fit/score split per seed; datasets with < 2 classes or a float target
with > 50 values are skipped as not classification. Each cell is sent to the parent as soon as it is scored; a failed cell
records why; a fit flagged as suspended (beta.evaluate.InfrastructureError) is tried once more.
One JSON row per (dataset, seed) in --out: {"dataset", "seed", "arm": "tw3n", "block", "time_limit", "status", "scores": {name:
accuracy}, "f1", "errors", "cell_seconds", data shape, "seconds", "code", "design"}. A rerun with the same --out skips finished
(dataset, seed) pairs. experiments/twise/build_matrix.py turns the rows into a performance matrix.

  python experiments/twise/score_pipelines.py --block 1 --library --shard 0/8 --out results/twise/b1_s0.jsonl
  python experiments/twise/score_pipelines.py --block 2 --datasets 1066 1471 --out results/twise/b2_try.jsonl
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import signal
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
TWISE = ROOT / "assets" / "twise"
SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
CAP, FIT_SHARE, SAMPLE_SEED = 5000, 0.75, 0
CELL_TIMEOUT_S = 300


class CellTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise CellTimeout(f"cell over {CELL_TIMEOUT_S} s")


def _split(n, y, share, seed):
    from sklearn.model_selection import train_test_split
    strat = y if y.value_counts().min() >= 2 else None
    return train_test_split(np.arange(n), train_size=share, random_state=seed, stratify=strat)


DESIGN, BLOCK = TWISE / "tw3n.json", 1  # set by main() from --design / --block


def load_pipelines():
    from beta.config import OPERATORS
    design = json.loads(DESIGN.read_text())
    pipes = design["pipelines"]
    tw36 = [f"tw36_{i:02d}" for i in range(36)]
    assert len(pipes) == 180 and len(design["blocks"]) == 5, "not the nested t-wise design"
    assert [n for b in design["blocks"] for n in b] == [p["name"] for p in pipes] and design["blocks"][0] == tw36
    assert all(len(b) == 36 for b in design["blocks"]) and 1 <= BLOCK <= 5, BLOCK
    for p in pipes:
        assert set(p) == {"name", *OPERATORS} and all(p[s] in OPERATORS[s] for s in OPERATORS), p
    assert len({tuple(p[s] for s in OPERATORS) for p in pipes}) == len(pipes)
    if BLOCK:
        keep = set(design["blocks"][BLOCK - 1])
        pipes = [p for p in pipes if p["name"] in keep]
        assert len(pipes) == 36
    return pipes


def why_failed(cfg, X_fit, y_fit, X_sc):
    from beta.pipeline import Pipeline
    try:
        pipe = Pipeline(dict(cfg))
        Xf, yf = pipe.fit_transform(X_fit, y_fit)
        Xs = pipe.transform(X_sc)
    except Exception as e:  # noqa: BLE001
        return f"pipeline: {type(e).__name__}: {str(e)[:140]}"
    if Xf.empty or Xs.empty:
        return "pipeline output empty"
    return "AutoGluon fitted no model"


def _arff_to_sklearn_cache(dataset_id):
    """Download OpenML's ARFF file of the dataset COMPLETELY into the cache file sklearn's fetch_openml reads, resuming with HTTP Range
    requests each time the server drops the connection. fetch_openml then parses it with its own parser and checks its md5 as usual."""
    import gzip
    import http.client
    import shutil
    import urllib.request
    from urllib.parse import urlparse
    from sklearn.datasets import get_data_home
    from sklearn.datasets._openml import _get_local_path
    get = lambda url: urllib.request.urlopen(url, timeout=600).read()  # noqa: E731
    url = json.loads(get(f"https://api.openml.org/api/v1/json/data/{int(dataset_id)}"))["data_set_description"]["url"]
    local = _get_local_path(urlparse(url).path.lstrip("/"), os.path.join(str(get_data_home()), "openml"))
    os.makedirs(os.path.dirname(local), exist_ok=True)
    part, total = local + ".part", None
    if os.path.exists(part):
        os.unlink(part)
    for attempt in range(60):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if total is not None and have >= total:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "Accept-Encoding": "identity"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                resumed = r.status == 206
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1]) if resumed else int(r.headers["Content-Length"])
                with open(part, "ab" if resumed else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
        except (OSError, http.client.HTTPException):
            time.sleep(min(60, 5 * (attempt + 1)))
    if total is None or os.path.getsize(part) != total:
        raise OSError(f"ARFF of {dataset_id}: {os.path.getsize(part) if os.path.exists(part) else 0} of {total} bytes after retries")
    with open(part, "rb") as src, gzip.open(local + ".tmp", "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    os.replace(local + ".tmp", local)
    os.unlink(part)


def load_dataset(dataset_id):
    """beta.data.load_openml (sklearn fetch_openml) with two download fallbacks. The data is
    always fetch_openml's own reading of OpenML's ARFF file, md5 checked; only how the file is downloaded changes:
    - HTTP 429 / 5xx / network errors: up to 4 more tries, 60, 120, 240, 480 s apart;
    - "md5 checksum ... does not match": the OpenML server dropped the connection mid-file (1366 on 2026-12-12: 353,675 of 1,000,000
      rows arrived), and sklearn's own retry downloads the same way. The file is then downloaded completely with resumed requests into
      sklearn's cache (_arff_to_sklearn_cache) and load_openml runs again: sklearn reads that file and checks the md5; if it still
      does not match, the error stands and the dataset stays unscored."""
    import urllib.error
    from beta.data import load_openml
    for wait in (60, 120, 240, 480, None):
        try:
            return load_openml(int(dataset_id))
        except urllib.error.HTTPError as e:
            if wait is None or not (e.code == 429 or e.code >= 500):
                raise
        except urllib.error.URLError:
            if wait is None:
                raise
        except ValueError as e:
            if "md5 checksum" not in str(e):
                raise
            _arff_to_sklearn_cache(int(dataset_id))
            return load_openml(int(dataset_id))
        time.sleep(wait)


def one_dataset(dataset_id, seeds, time_limit, q, design=None, block=0):
    """Child process: puts ("cell", seed, name, payload) per pipeline, ("meta", seed, payload) per seed, or ("skip", reason) once."""
    from beta.evaluate import InfrastructureError, autogluon_score, compute_metric
    from beta.data import load_openml
    from sklearn.preprocessing import LabelEncoder
    global DESIGN, BLOCK
    if design:
        DESIGN, BLOCK = Path(design), block
    pipes = load_pipelines()
    signal.signal(signal.SIGALRM, _alarm)
    try:
        ds = load_dataset(int(dataset_id))  # same data; the fallbacks act only after a failed download
    except Exception as e:  # noqa: BLE001
        q.put(("skip", f"load failed: {type(e).__name__}: {str(e)[:200]}")); return
    X, y = ds.X.reset_index(drop=True), ds.y.reset_index(drop=True)
    keep = y.notna().to_numpy()
    X, y = X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True)
    n_classes = int(y.nunique())
    if n_classes < 2 or (pd.api.types.is_float_dtype(y) and n_classes > 50):
        q.put(("skip", f"not classification ({n_classes} distinct targets)")); return
    n_rows_full = len(X)
    if len(X) > CAP:
        idx, _ = _split(len(X), y, CAP, SAMPLE_SEED)
        X, y = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    y_enc = pd.Series(LabelEncoder().fit_transform(y.astype(str)), name=y.name)
    n_cat = int(sum(not pd.api.types.is_numeric_dtype(X[c]) for c in X.columns))
    for seed in seeds:
        fit, score = _split(len(X), y, FIT_SHARE, seed)
        X_fit, y_fit = X.iloc[fit].reset_index(drop=True), y_enc.iloc[fit].reset_index(drop=True)
        X_sc, y_sc = X.iloc[score].reset_index(drop=True), y_enc.iloc[score].reset_index(drop=True)
        q.put(("meta", seed, {"n_rows_full": n_rows_full, "n_rows": len(X), "n_features": int(X.shape[1]), "n_categorical": n_cat,
                              "n_missing_cells": int(X.isna().sum().sum()), "n_classes": n_classes, "n_fit": len(fit),
                              "n_score": len(score)}))
        for cfg in pipes:
            t0 = time.time()
            payload = {}
            for attempt in (1, 2):
                pred = {}
                signal.alarm(CELL_TIMEOUT_S)
                try:
                    acc = autogluon_score(dict(cfg), X_fit, y_fit, X_sc, y_sc, time_limit=time_limit, eval_metric="accuracy",
                                          predictions_out=pred)
                    signal.alarm(0)
                    if acc is None:
                        payload = {"error": why_failed(cfg, X_fit, y_fit, X_sc)}
                    else:
                        payload = {"acc": float(acc), "f1": compute_metric(pred["y_true"], pred["y_pred"], "f1_macro")}
                    break
                except InfrastructureError as e:
                    signal.alarm(0)
                    payload = {"error": f"suspended fit (attempt {attempt}): {str(e)[:120]}"}
                except Exception as e:  # noqa: BLE001  (CellTimeout included)
                    signal.alarm(0)
                    payload = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
                    break
            payload["seconds"] = round(time.time() - t0, 1)
            q.put(("cell", seed, cfg["name"], payload))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="+", help="OpenML ids; or --library")
    ap.add_argument("--library", action="store_true", help="the 848 library datasets of assets/twise/library_columns.json")
    ap.add_argument("--shard", default="0/1", help="i/n: only every n-th dataset from the i-th (split the work over machines)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--time-limit", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--design", type=Path, default=TWISE / "tw3n.json")
    ap.add_argument("--block", type=int, required=True, choices=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    if a.library:
        cols = json.loads((TWISE / "library_columns.json").read_text())["columns"]
        a.datasets = list(dict.fromkeys(int(c.removeprefix("D_").split(".")[0]) for c in cols))
    if not a.datasets:
        ap.error("give --datasets or --library")
    i, n = map(int, a.shard.split("/"))
    if not 0 <= i < n:
        ap.error("--shard i/n needs 0 <= i < n")
    a.datasets = a.datasets[i::n]
    global DESIGN, BLOCK
    DESIGN, BLOCK = a.design.resolve(), a.block
    arm = "tw3n"
    design_sha = hashlib.sha256(DESIGN.read_bytes()).hexdigest()[:12]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if (r.get("arm") == arm and r.get("time_limit") == a.time_limit and r.get("block", 0) == BLOCK
                    and r.get("status") in ("ok", "error")):
                done.add((r["dataset"], r["seed"]))
    n_pipes = len(load_pipelines())
    dataset_timeout = int(n_pipes * (2 * a.time_limit + 60) * 1.5)
    base = {"arm": arm, "time_limit": a.time_limit, "code": f"tw:{SHA}", "design": f"{DESIGN.name}:{design_sha}",
            **({"block": BLOCK} if BLOCK else {}),
            "scorer": f"beta.evaluate.autogluon_score best_quality IdentityFeatureGenerator {a.time_limit}s",
            "cap_rows": CAP, "fit_share": FIT_SHARE}
    for d in a.datasets:
        seeds = [s for s in a.seeds if (d, s) not in done]
        if not seeds:
            continue
        ctx = mp.get_context("fork")
        q = ctx.Queue()
        child = ctx.Process(target=one_dataset, args=(d, seeds, a.time_limit, q, str(DESIGN), BLOCK))
        t0 = time.time(); child.start()
        rows = {s: {"scores": {}, "f1": {}, "errors": {}, "cell_seconds": {}} for s in seeds}
        skip = None
        while True:  # drain while the child runs, so a full queue never blocks it
            try:
                msg = q.get(timeout=5)
            except Exception:  # noqa: BLE001  (queue.Empty)
                if not child.is_alive() or time.time() - t0 > dataset_timeout:
                    break
                continue
            if msg[0] == "skip":
                skip = msg[1]
            elif msg[0] == "meta":
                rows[msg[1]].update(msg[2])
            else:
                _, s, name, p = msg
                rows[s]["cell_seconds"][name] = p["seconds"]
                if "acc" in p:
                    rows[s]["scores"][name], rows[s]["f1"][name] = p["acc"], p["f1"]
                else:
                    rows[s]["errors"][name] = p["error"]
        if child.is_alive():
            child.terminate(); child.join(10)
        while not q.empty():  # cells sent just before the end
            msg = q.get()
            if msg[0] == "cell":
                _, s, name, p = msg
                rows[s]["cell_seconds"][name] = p["seconds"]
                if "acc" in p:
                    rows[s]["scores"][name], rows[s]["f1"][name] = p["acc"], p["f1"]
                else:
                    rows[s]["errors"][name] = p["error"]
        for s in seeds:
            r = rows[s]
            if skip:
                r = {"status": "error", "error": skip}
            else:
                missing = n_pipes - len(r["scores"]) - len(r["errors"])
                if missing:
                    r["error"] = (f"dataset ended with {missing} pipelines unscored (exit {child.exitcode}, "
                                  f"{time.time() - t0:.0f} s; limit {dataset_timeout} s)")
                r["status"] = "ok" if r["scores"] else "error"
            r["seconds"] = round(time.time() - t0, 1)
            with out.open("a") as fh:
                fh.write(json.dumps({"dataset": d, "seed": s, **base, **r}) + "\n")
            print(f"{time.strftime('%H:%M')} {d} seed={s} {r['status']} cells={len(r.get('scores', {}))}/{n_pipes} "
                  f"{r['seconds']}s {r.get('error', '')[:80]}", flush=True)


if __name__ == "__main__":
    main()
