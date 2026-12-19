"""ODF (2026-12-18, professor item 2 ONLY): the locked BETA arm OHE with Eq. 14 over THREE candidates on the validation rows:
P_search, P_trans and P_default. Everything else is OHE: OpenML library meta-features and encoder_tw36oh.pt (professor item 3,
the self-computed meta-features, is NOT applied here), no text-column second search, same patches. P_default is AutoGluon's own
preprocessing, experiments/run_rq1.run_default (the Default column's call), fitted on the training rows and scored on the validation
rows with the same time as the other candidates; a tie keeps the earlier candidate (default, search, transfer; user 2026-12-18: on a tie keep P_default). If it wins, the
final test score is run_default on the training rows scored on the test rows. Code of the P_default parts = kb/osm/run_osm.py."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, os.environ.get("BETA_SRC", "/tmp/src"))
import run_oh  # noqa: E402  (installs OHE, its logging and its fixes on run_dev)

D = run_oh.D
E, A, R = D.E, D.A, D.R
MECH = D.MECH

DEFAULT_CFG = {s: "autogluon_default" for s in D.STEPS}
DEFAULT_KEY = D.key(DEFAULT_CFG)
_ag_prev = E.autogluon_score


def autogluon_score_odf(config, X_train, y_train, X_eval, y_eval, target_column="target", time_limit=60, eval_metric="accuracy",
                        predictions_out=None):
    if D.key(config) != DEFAULT_KEY:
        return _ag_prev(config, X_train, y_train, X_eval, y_eval, target_column=target_column, time_limit=time_limit,
                        eval_metric=eval_metric, predictions_out=predictions_out)
    res = R.run_default(X_train, y_train, X_eval, y_eval, time_limit, eval_metric, keep_predictions=predictions_out is not None)
    if predictions_out is not None and "predictions" in res:
        predictions_out.update(res["predictions"])
    MECH.setdefault("osm_default_fits", []).append({"rows": len(y_eval), "time_limit": time_limit, "score": D._f(float(res["score"])),
                                                    "models": len(res.get("models") or [])})
    return float(res["score"])


def candidates_odf(search_config, transfer_config):
    return [("default", dict(DEFAULT_CFG)), ("search", search_config), ("transfer", transfer_config)]  # a tie keeps the earlier one: default first (user, 2026-12-18)


_select = D.make_select(candidates_odf)


def select_odf(*a, **k):
    chosen, _source = _select(*a, **k)
    MECH["osm_select"] = {c["name"]: c["val"] for c in MECH.get("candidates", [])}
    return chosen, MECH["chosen"]


def patch_odf(kb, lib, cfg) -> dict:
    fixes = run_oh.patch_fixes(kb, lib, cfg)
    assert (E, "select_final") not in fixes, "OHE's patches already replace select_final"
    return {**fixes, (E, "select_final"): select_odf}


E.autogluon_score = autogluon_score_odf
_dev_line_prev = D.dev_line


def _dev_line_odf(out, line):
    for k in ("osm_select", "osm_default_fits"):
        if k in MECH and k not in line:
            line[k] = MECH[k]
    _dev_line_prev(out, line)


D.dev_line = _dev_line_odf
D.VARIANTS_TW36["ODF"] = D.Variant("transfer", run_oh.KB_NAME, base="OHE", patches=patch_odf)
D.SHA = D.SHA + "+odf:" + __import__("hashlib").sha256((HERE / "run_odf.py").read_bytes()).hexdigest()[:12]

if __name__ == "__main__":
    D.main()
