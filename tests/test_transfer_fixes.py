"""2026-12-16 fixes in the transfer step: eta of an operator no transferred pipeline uses, and ties for P_trans."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from beta import BETA, transfer
from beta.config import BETAConfig

OPS = {"scaling": ["none", "standard", "minmax"]}
CONFIGS = [
    {"name": "p_none", "scaling": "none"},
    {"name": "p_std_a", "scaling": "standard"},
    {"name": "p_std_b", "scaling": "standard"},
    {"name": "p_mm", "scaling": "minmax"},
]


def test_absent_options_get_their_own_column_mean_not_one_shared_minimum():
    # neighbour D1: only p_none is transferred; 'standard' scores 0.70 / 0.80 there, 'minmax' 0.50
    matrix = pd.DataFrame({"D1": [0.90, 0.70, 0.80, 0.50]}, index=[c["name"] for c in CONFIGS])
    top_h = {"D1": [("p_none", 0.90)]}
    old = transfer.aggregate_heuristics(top_h, CONFIGS, OPS)
    new = transfer.aggregate_heuristics(top_h, CONFIGS, OPS, performance_matrix=matrix)
    assert old["scaling"].tolist() == [0.90, 0.90, 0.90]  # before: both absent options = the step's lowest observed value
    assert np.allclose(new["scaling"], [0.90, 0.75, 0.50])  # now: told apart by the neighbour's own column
    assert transfer.normalize_with_floor(new)["scaling"][1] > transfer.normalize_with_floor(new)["scaling"][2]


def test_absent_option_without_any_measured_score_keeps_the_step_minimum():
    matrix = pd.DataFrame({"D1": [0.90, 0.70, 0.80, np.nan]}, index=[c["name"] for c in CONFIGS])
    new = transfer.aggregate_heuristics({"D1": [("p_none", 0.90), ("p_std_b", 0.80)]}, CONFIGS, OPS, performance_matrix=matrix)
    assert np.allclose(new["scaling"], [0.90, 0.80, 0.80])  # 'standard' from P_trans (0.80); 'minmax' unmeasured -> minimum


def test_tie_for_the_best_score_goes_to_the_higher_library_mean_not_the_first_row():
    col = pd.Series([0.80, 0.90, 0.90, 0.60], index=["p_none", "p_std_a", "p_std_b", "p_mm"])
    lib_mean = pd.Series({"p_none": 0.7, "p_std_a": 0.6, "p_std_b": 0.8, "p_mm": 0.5})
    assert transfer.rank_pipelines(col, None)[0][0] == "p_std_a"  # row order: the first row of the tie
    assert transfer.rank_pipelines(col, lib_mean)[0][0] == "p_std_b"  # library mean decides
    assert [n for n, _ in transfer.rank_pipelines(col, lib_mean)] == ["p_std_b", "p_std_a", "p_none", "p_mm"]


def _stub_beta(rule: str) -> BETA:
    names = [c["name"] for c in CONFIGS]
    perf = pd.DataFrame({"D1": [0.80, 0.90, 0.90, 0.60], "D2": [0.70, 0.50, 0.90, 0.40]}, index=names)
    cfg = BETAConfig()
    cfg.transfer.tie_break = rule
    b = BETA.__new__(BETA)
    b.config, b.pipeline_configs = cfg, CONFIGS
    b.library = SimpleNamespace(performance_matrix=perf, performance_matrix_imputed=perf)
    return b


def test_beta_p_trans_uses_the_configured_tie_break():
    # D1 ties p_std_a / p_std_b at 0.90; library means: p_std_a 0.70, p_std_b 0.90
    assert _stub_beta("library_mean")._best_transferred_pipeline([("D1", 1.0)])["name"] == "p_std_b"
    assert _stub_beta("row_order")._best_transferred_pipeline([("D1", 1.0)])["name"] == "p_std_a"


def test_defaults_are_the_fixed_rules():
    t = BETAConfig().transfer
    assert (t.absent_eta, t.tie_break) == ("column", "library_mean")
