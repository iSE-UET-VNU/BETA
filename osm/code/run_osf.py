"""BETA-OSM (2026-12-17, professor's items 2 and 3; Josh: "top priority is to get the new beta version using metafeatures calculation
for both training and for held out datasets then ... calculate on val for P_search P_transfer and P_default of autogluon to choose the
final pipeline"). Built on the latest BETA, arm OHE of kb/oh/run_oh.py (embedded unchanged next to this file, as are run_dev.py,
run_fallback.py and score_tw.py). This file only adds the KB "tw36osm" and the arm "OSM":

  KB tw36osm -> the SAME performance matrix and 36 reference pipelines as tw36oh (performance_matrix_tw36oh.csv,
                reference_pipelines_tw36oh.json, SHA-256 checked), but
                - the library meta-features are library_metafeatures_osm.csv, computed by kb/osm/libmf_osm.py with
                  beta.metafeatures.compute_metafeatures, i.e. the SAME function the query's meta-features come from
                  (query_metafeatures "non_test": the query's training + validation rows). Before: the library came from
                  OpenML's table (Weka on the full data) and only the query was computed in Python (professor item 3).
                - encoder_tw36osm.pt: beta.similarity.train_similarity_encoder (seed 42) on that table, the step train_nl.py
                  runs, trained ONCE (kb/osm/build_osm_assets.py) and shipped to every slice, SHA-256 checked.
  arm OSM    -> OHE's patches (eta whole-column fix, P_trans tie by library mean), plus:
     (1) Eq. 14 over THREE candidates on the validation rows: P_search, P_trans and P_default. P_default is AutoGluon's own
         preprocessing: experiments/run_rq1.run_default, i.e. TabularPredictor best_quality with AutoGluon's DEFAULT feature
         generator on the raw rows (the "Default Preprocessing" column's call), fitted on the training rows and scored on the
         validation rows with the same 60 s as the other two candidates. The highest validation score wins; a tie keeps the
         earlier candidate (order search, transfer, default), so P_default wins ties. If P_default
         is chosen, the final test score is run_default fitted on the training rows and scored on the test rows with the slice's
         --time-limit (300 s): the same call as the Default column.
     (2) a second search only when the first finds nothing on a query with a non-numeric column: if beta.aco.search scored
         no pipeline (every one failed), and the query's training rows have a column whose dtype is not numeric, the search
         runs once more, same seed and budget, with encoding "none" removed (encoding "onehot" only). Otherwise the search is
         exactly OHE's. Reason (2026-12-17, reproduced on 44956 and 100000 seeds 0-1): eta's stretch to [0.05, 1] made "none"
         20 times more likely than "onehot", every "none" pipeline failed on those two datasets' text columns, so the search
         scored nothing and BETA fell back to P_trans without Eq. 14 (8 runs). "none" is NOT removed up front, because it
         runs fine on other text datasets: OHE's final pipeline used "none" on 802, 862 and 40663 (9 runs).
Every DEV line also logs: osm_select (the three validation scores), osm_encoding_retry, and the SHA-256 of the meta-feature table,
the encoder and beta/metafeatures.py that were used.
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, os.environ.get("BETA_SRC", "/tmp/src"))
import run_oh  # noqa: E402  (installs OHE, its logging and its fixes on run_dev)

D = run_oh.D
E, A, R = D.E, D.A, D.R
MECH, SPLIT = D.MECH, D.SPLIT

KB = "tw36osf"
MF = HERE / "library_metafeatures_osm.csv"
ENC = HERE / "encoder_tw36osm.pt"
OSM_MANIFEST = json.loads((HERE / "manifest_osm.json").read_text())["tw36osm"]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- the KB: tw36oh's matrix and pipelines, the self-computed library meta-features, the encoder trained on them --------------
assert _sha(MF) == OSM_MANIFEST["metafeatures_sha256"], "library_metafeatures_osm.csv differs from manifest_osm.json"
assert _sha(ENC) == OSM_MANIFEST["encoder_sha256"], "encoder_tw36osm.pt differs from manifest_osm.json"
MF_SHA, ENC_SHA = _sha(MF), _sha(ENC)
METAFEATURES_PY_SHA = _sha(Path(D.beta.metafeatures.__file__))
if OSM_MANIFEST.get("metafeatures_py_sha256"):  # the library table was computed with this beta/metafeatures.py
    assert METAFEATURES_PY_SHA == OSM_MANIFEST["metafeatures_py_sha256"], "beta/metafeatures.py differs from the one the library used"
mat, pipes, _enc = D.KB_FILES["tw36oh"]
D.KB_FILES[KB] = (mat, pipes, ENC)
D.MANIFEST[KB] = {**D.MANIFEST["tw36oh"], "encoder_sha256": ENC_SHA, "library": int(OSM_MANIFEST["library"])}
D.DEFAULT_METAFEATURES = MF

# OSF: the library table has 41 columns, no NaN. A query value that is NaN (no numeric column) becomes the library column minimum (the same
# "not applicable" value the table uses), not the mean the library imputer would give. Columns the table does not have are dropped by beta's reindex.
import pandas as _pd
_MINS = _pd.read_csv(MF, index_col=0).min()
_query_prev = D.beta.metafeatures.query_metafeatures


def _query_fill(*a, **k):
    q = dict(_query_prev(*a, **k))
    for c, mn in _MINS.items():
        v = q.get(c)
        if v is None or not math.isfinite(float(v)):
            q[c] = float(mn)
    return q


D.beta.metafeatures.query_metafeatures = _query_fill  # run_dev.load_kb builds the ReferenceLibrary from this table (module global, read at call time)

DEFAULT_CFG = {s: "autogluon_default" for s in D.STEPS}  # P_default's marker; only the wrapper below ever fits it
DEFAULT_KEY = D.key(DEFAULT_CFG)
_ag_prev = E.autogluon_score


def autogluon_score_osm(config, X_train, y_train, X_eval, y_eval, target_column="target", time_limit=60, eval_metric="accuracy",
                        predictions_out=None):
    """beta.evaluate.autogluon_score, except for P_default's marker: run_rq1.run_default on the raw rows (AutoGluon's own
    preprocessing), the Default column's call. Used by Eq. 14 (validation rows) and by the final test fit (test rows)."""
    if D.key(config) != DEFAULT_KEY:
        return _ag_prev(config, X_train, y_train, X_eval, y_eval, target_column=target_column, time_limit=time_limit,
                        eval_metric=eval_metric, predictions_out=predictions_out)
    res = R.run_default(X_train, y_train, X_eval, y_eval, time_limit, eval_metric, keep_predictions=predictions_out is not None)
    if predictions_out is not None and "predictions" in res:
        predictions_out.update(res["predictions"])
    MECH.setdefault("osm_default_fits", []).append({"rows": len(y_eval), "time_limit": time_limit, "score": D._f(float(res["score"])),
                                                    "models": len(res.get("models") or [])})
    return float(res["score"])


def candidates_osm(search_config, transfer_config):
    return [("default", dict(DEFAULT_CFG)), ("search", search_config), ("transfer", transfer_config)]  # a tie keeps the earlier one: default first (user, 2026-12-18)


_select_osm = D.make_select(candidates_osm)


def select_osm(*a, **k):
    chosen, _source = _select_osm(*a, **k)
    MECH["osm_select"] = {c["name"]: c["val"] for c in MECH.get("candidates", [])}
    return chosen, MECH["chosen"]  # "search" | "transfer" | "default" (run_dev's own select returns only search/transfer)


def masked_search(options, eta, evaluate_fn, **kwargs):
    """beta.aco.search; if it scored nothing and the query's training rows have a non-numeric column, once more without
    encoding "none" (same arguments otherwise)."""
    res = SEARCH_BASE(options, eta, evaluate_fn, **kwargs)
    X_train = SPLIT["X_train"]
    text_cols = [str(c) for c in X_train.columns if not D.pd.api.types.is_numeric_dtype(X_train[c])]
    if res or not text_cols or "none" not in options["encoding"] or "onehot" not in options["encoding"]:
        MECH["osm_encoding_retry"] = {"used": False, "n_text_columns": len(text_cols), "first_found": len(res)}
        return res
    stats = kwargs.get("stats")
    first = dict(stats) if stats is not None else None
    keep = [i for i, o in enumerate(options["encoding"]) if o != "none"]
    options2 = {**options, "encoding": [options["encoding"][i] for i in keep]}
    eta2 = {**eta, "encoding": np.asarray(eta["encoding"])[keep]}
    res2 = SEARCH_BASE(options2, eta2, evaluate_fn, **kwargs)
    MECH["osm_encoding_retry"] = {"used": True, "removed": ["none"], "text_columns": text_cols[:20], "n_text_columns": len(text_cols),
                                  "first_search": first, "found": len(res2)}
    return res2


SEARCH_BASE = D.BASE[(A, "search")]


def patch_osm(kb, lib, cfg) -> dict:
    assert kb.name == KB, kb.name
    fixes = run_oh.patch_fixes(kb, lib, cfg)
    assert (E, "select_final") not in fixes and (A, "search") not in fixes, "OHE's patches already replace a point OSM replaces"
    return {**fixes, (E, "select_final"): select_osm, (A, "search"): masked_search}


# E.autogluon_score stays wrapped for every arm: the wrapper only differs for the P_default marker, which only OSM produces.
E.autogluon_score = autogluon_score_osm

_dev_line_prev = D.dev_line


def _dev_line_osm(out, line):
    for k in ("osm_select", "osm_encoding_retry", "osm_default_fits"):
        if k in MECH and k not in line:
            line[k] = MECH[k]
    line["osm_files"] = {"metafeatures_sha256": MF_SHA, "encoder_sha256": ENC_SHA, "metafeatures_py_sha256": METAFEATURES_PY_SHA}
    _dev_line_prev(out, line)


D.dev_line = _dev_line_osm
D.VARIANTS_TW36["OSF"] = D.Variant("transfer", KB, base="OHE", patches=patch_osm)
D.SHA = D.SHA + "+osf:" + _sha(HERE / "run_osf.py")[:12]

if __name__ == "__main__":
    D.main()
