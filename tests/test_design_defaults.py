"""BETA's design settings: Eq. 14's two AutoGluon fits at select_time_limit (60 s), the final test fit at
autogluon_time_limit (300 s), the search capped at aco.time_budget (300 s), and the top H of each neighbour keeping
pipelines tied with the H-th best score (transfer.top_h_ties = "equal")."""
from pathlib import Path

import pandas as pd
import pytest
from sklearn.datasets import make_classification

import beta
from beta import BETA, BETAConfig
from beta.transfer import top_h_pipelines

ROOT = Path(__file__).resolve().parent.parent


def test_defaults_are_the_design():
    cfg = BETAConfig()
    assert cfg.select_time_limit == 60 and cfg.autogluon_time_limit == 300
    assert cfg.aco.time_budget == 300 and cfg.transfer.top_h_ties == "equal" and cfg.transfer.top_h == 3


def test_default_yaml_says_the_same():
    a, b = BETAConfig(), BETAConfig.from_yaml(ROOT / "configs" / "default.yaml")
    assert (b.select_time_limit, b.autogluon_time_limit, b.aco.time_budget, b.transfer.top_h_ties) == \
           (a.select_time_limit, a.autogluon_time_limit, a.aco.time_budget, a.transfer.top_h_ties)


def test_every_design_setting_can_be_switched_back():
    cfg = BETAConfig()
    for item in ("aco.time_budget=none", "transfer.top_h_ties=none", "select_time_limit=300"):
        key, _, value = item.partition("=")
        cfg.override(key, value)
    assert cfg.aco.time_budget is None and cfg.transfer.top_h_ties == "none" and cfg.select_time_limit == 300


def _matrix():
    # neighbour "D_1": p1 0.9, then p2 / p3 / p4 tied at 0.8 for places 2-4, p5 0.7; neighbour "D_2": no tie at place 3
    return pd.DataFrame({"D_1": [0.9, 0.8, 0.8, 0.8, 0.7], "D_2": [0.9, 0.8, 0.7, 0.6, 0.5]},
                        index=["p1", "p2", "p3", "p4", "p5"])


def test_equal_ties_keeps_every_pipeline_tied_with_the_third():
    kept = top_h_pipelines(_matrix(), [("D_1", 1.0)], 3, ties="equal")["D_1"]
    assert [n for n, _ in kept] == ["p1", "p2", "p3", "p4"]


def test_without_a_tie_equal_keeps_exactly_h():
    m = _matrix()
    assert top_h_pipelines(m, [("D_2", 1.0)], 3, ties="equal") == top_h_pipelines(m, [("D_2", 1.0)], 3, ties="none")
    assert len(top_h_pipelines(m, [("D_2", 1.0)], 3, ties="equal")["D_2"]) == 3


def test_ties_none_keeps_exactly_h_and_bad_values_are_refused():
    assert len(top_h_pipelines(_matrix(), [("D_1", 1.0)], 3, ties="none")["D_1"]) == 3
    with pytest.raises(ValueError):
        top_h_pipelines(_matrix(), [("D_1", 1.0)], 3, ties="tolerant")


@pytest.fixture(scope="module")
def model():
    return BETA.from_pretrained()


def test_eq14_and_the_test_fit_get_their_own_time_limits(model, monkeypatch):
    seen = {}

    def select_final(search_config, transfer_config, evaluator, *rows, **kw):
        seen["select"] = rows[4]  # X_train, y_train, X_val, y_val, then the time limit
        return search_config, "search"

    def test_score(chosen, evaluator, X_train, y_train, X_test, y_test, time_limit, **kw):
        seen["test"] = time_limit
        return 0.5

    monkeypatch.setattr(beta.evaluate, "select_final", select_final)
    monkeypatch.setattr(beta.evaluate, "test_score", test_score)
    X, y = make_classification(n_samples=160, n_features=6, n_informative=4, random_state=0)
    cfg = BETAConfig()
    cfg.aco.n_ants, cfg.aco.n_iterations = 5, 3
    BETA(model.library, model.encoder, model.pipeline_configs, cfg).recommend(
        X=pd.DataFrame(X, columns=[f"f{i}" for i in range(6)]), y=pd.Series(y), dataset_id="query")
    assert seen == {"select": 60, "test": 300}


def test_recommend_uses_the_tie_rule(model, monkeypatch):
    calls = []
    real = beta.transfer.top_h_pipelines
    monkeypatch.setattr(beta.transfer, "top_h_pipelines", lambda *a, **k: calls.append(k.get("ties")) or real(*a, **k))
    X, y = make_classification(n_samples=160, n_features=6, n_informative=4, random_state=0)
    cfg = BETAConfig()
    cfg.ablation.mode = "transfer_only"
    BETA(model.library, model.encoder, model.pipeline_configs, cfg).recommend(
        X=pd.DataFrame(X, columns=[f"f{i}" for i in range(6)]), y=pd.Series(y), dataset_id="query")
    assert calls == ["equal"]
