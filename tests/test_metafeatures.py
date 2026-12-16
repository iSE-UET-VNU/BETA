import numpy as np
import pandas as pd
import pytest

from beta import metafeatures


def _data(n=60, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"num": rng.normal(size=n), "two_values": rng.randint(0, 2, size=n), "cat": rng.choice(["a", "b", "c"], n)})
    y = pd.Series(rng.randint(0, 2, size=n))  # label-encoded class, as the loaders produce
    return X, y


def test_label_encoded_class_counts_as_symbolic_like_openml():
    X, y = _data()
    mf = metafeatures.compute_metafeatures(X, y)
    assert (mf["NumberOfNumericFeatures"], mf["NumberOfSymbolicFeatures"]) == (2, 2)  # cat + class
    assert mf["NumberOfBinaryFeatures"] == 1  # only the class; a numeric 0/1 column is not "binary" in OpenML


def test_non_test_mode_ignores_the_full_dataset_table():
    X, y = _data()
    table = pd.DataFrame({"NumberOfInstances": [999]}, index=["1066"])
    mf = metafeatures.query_metafeatures("non_test", "1066", table, X, y, X.iloc[:48], y.iloc[:48])
    assert mf["NumberOfInstances"] == 48


def test_lookup_mode_reads_the_table():
    X, y = _data()
    table = pd.DataFrame({"NumberOfInstances": [999]}, index=["1066"])
    assert metafeatures.query_metafeatures("lookup", "1066", table, X, y, X, y)["NumberOfInstances"] == 999


def test_recommend_never_shows_test_rows_to_retrieval(monkeypatch):
    pytest.importorskip("torch")
    from beta import BETA, BETAConfig
    from beta.data import split_train_val_test

    X, y = _data(100, seed=1)
    X["row"] = np.arange(100)
    seen = {}
    original = metafeatures.compute_metafeatures

    def spy(X_seen, y_seen, seed=42):
        seen["rows"] = set(X_seen["row"])
        return original(X_seen, y_seen, seed=seed)

    monkeypatch.setattr(metafeatures, "compute_metafeatures", spy)
    cfg = BETAConfig()
    cfg.aco.n_ants, cfg.aco.n_iterations = 2, 1
    BETA.from_pretrained(cfg).recommend(X=X, y=y, dataset_id="D_1066")  # 1066 is in the table
    test_rows = set(split_train_val_test(X, y, 0.2, 0.2, cfg.seed)[4]["row"])
    assert seen["rows"] and not seen["rows"] & test_rows
    assert len(seen["rows"]) == 80


# ---- 2026-12-16: the 107 OpenML columns (r1_prof/BUGS.md bug 1, 1b, 1c) ------------------------------------------------------
def _mixed(n=240, k=3, seed=0):
    rng = np.random.RandomState(seed)
    y = pd.Series(rng.randint(0, k, size=n))
    X = pd.DataFrame({"a": rng.normal(size=n) + y, "b": rng.exponential(size=n), "c": rng.randint(0, 5, size=n).astype(float),
                      "cat": pd.Categorical(rng.choice(["u", "v", "w"], n)), "flag": pd.Categorical(rng.choice(["t", "f"], n))})
    return X, y


def _columns():
    from beta.config import DEFAULT_METAFEATURES
    return list(pd.read_csv(DEFAULT_METAFEATURES, index_col=0, nrows=1).columns)


def test_every_openml_column_is_computed_for_a_query():
    X, y = _mixed()
    mf = metafeatures.compute_metafeatures(X, y)
    expected = [c for c in _columns() if c not in metafeatures.NOT_REPRODUCED]
    missing = [c for c in expected if not np.isfinite(float(mf.get(c, np.nan)))]
    assert not missing, f"{len(missing)} of {len(expected)} columns missing: {missing[:8]}"  # before: 76 of 107 missing


def test_landmarkers_do_not_depend_on_the_split_seed():
    X, y = _mixed()
    a, b = metafeatures.compute_metafeatures(X, y, seed=0), metafeatures.compute_metafeatures(X, y, seed=7)
    moved = [c for c in a if not (a[c] == b[c] or (pd.isna(a[c]) and pd.isna(b[c])))]
    assert not moved, moved  # before: every landmarker moved with the seed (10-fold CV seeded by the split seed)


def test_multiclass_auc_is_defined():
    X, y = _mixed(k=3)
    mf = metafeatures.compute_metafeatures(X, y)
    assert 0.0 <= mf["NaiveBayesAUC"] <= 1.0 and 0.0 <= mf["DecisionStumpAUC"] <= 1.0  # before: NaN for 3+ classes


def test_openml_definitions_on_a_hand_computed_example():
    X = pd.DataFrame({"n": [1.0, 2.0, 3.0, 10.0], "c": pd.Categorical(["p", "p", "q", "q"])})
    y = pd.Series([0, 0, 1, 1])
    mf = metafeatures.compute_107(X, y)
    assert mf["AutoCorrelation"] == pytest.approx(2 / 3)  # (n - 1 - 1 change) / (n - 1), rows in the given order
    assert mf["ClassEntropy"] == pytest.approx(1.0) and mf["MeanMutualInformation"] == pytest.approx(1.0)  # 'c' = the class
    assert (mf["NumberOfFeatures"], mf["NumberOfSymbolicFeatures"], mf["NumberOfBinaryFeatures"]) == (3, 2, 2)
    assert mf["MeanStdDevOfNumericAtts"] == pytest.approx(np.std([1, 2, 3, 10], ddof=1))
    assert mf["EquivalentNumberOfAtts"] == pytest.approx(1.0)


def test_recommend_passes_the_query_rows_in_their_original_order(monkeypatch):
    pytest.importorskip("torch")
    from beta import BETA, BETAConfig

    X, y = _data(100, seed=1)
    X["row"] = np.arange(100)
    seen = {}
    original = metafeatures.compute_metafeatures

    def spy(X_seen, y_seen, seed=42):
        seen["rows"] = list(X_seen["row"])
        return original(X_seen, y_seen, seed=seed)

    monkeypatch.setattr(metafeatures, "compute_metafeatures", spy)
    cfg = BETAConfig()
    cfg.aco.n_ants, cfg.aco.n_iterations = 2, 1
    BETA.from_pretrained(cfg).recommend(X=X, y=y, dataset_id="D_1066")
    assert len(seen["rows"]) == 80 and seen["rows"] == sorted(seen["rows"])  # before: training rows, then validation rows
