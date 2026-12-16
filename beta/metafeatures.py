"""OpenML meta-features m(D): table lookup, or computed for unseen datasets (2026-12-16: all 107 columns).

The 107 OpenML meta-features, computed in Python as close to OpenML's own characterizers as possible. Definitions from github.com/openml/EvaluationEngine (master, read 2026-12-16): fantail/dc/statistical/{SimpleMetaFeatures,
Statistical, AttributeEntropy}.java, fantail/dc/DCUntils.java, fantail/dc/landmarking/GenericLandmarker.java, features/CharacterizerFactory.java.

  simple       counts / percentages; the class counts among the features (NumberOfFeatures = predictors + 1, a nominal class is symbolic
               and binary if it has 2 values); NumberOfClasses = observed classes
  statistical  per NUMERIC attribute (missing dropped): mean, sample std (n-1), bias-corrected sample skewness and excess kurtosis
               (commons-math3 DescriptiveStatistics); non-finite values left out; Mean / Min / Max / Quartile1-3 over attributes with the
               commons-math3 legacy percentile (pos = p (n + 1) / 100)
  entropy      NOMINAL non-class attributes only, log2: AttributeEntropy H(A), MutualInformation H(C) - H(C|A) (a missing value counts as
               the first category, as the Java cast does); EquivalentNumberOfAtts = ClassEntropy / MeanMI; MeanNoiseToSignalRatio =
               (MeanAttributeEntropy - MeanMI) / MeanMI (both only when MeanMI > 0)
  AutoCorrelation  (n - 1 - #{i: y_i != y_i+1}) / (n - 1) in the rows' stored order (callers pass rows in original order)
  landmarkers  2-fold stratified CV, fixed seed 1 (OpenML: crossValidateModel(cls, data, 2, new Random(1))); ErrRate, Kappa and AUC on
               the POOLED predictions of both folds; AUC = class-weighted one-vs-rest (Weka weightedAreaUnderROC).
               DecisionStump, NaiveBayes (Gaussian numeric + Laplace frequencies nominal), kNN1N (range-normalised, nominal 0/1 distance),
               J48 (entropy tree, min 2 per leaf, C4.5 pessimistic pruning, confidence 0.25), REPTree (entropy tree, min 2 per leaf,
               grown on 2/3 of the fold and reduced-error pruned on the other 1/3, no depth limit), RandomTree (log2(p)+1 random
               attributes per node, seed 1, no depth limit), CfsSubsetEval_X = CFS (merit on MDL-discretised attributes, symmetric
               uncertainty, BestFirst forward with 5 non-improving expansions, redone inside each training fold) then J48.
               Why defaults and not the named options: in OpenML's own table the three J48 confidences, the three REPTree depths, the
               three RandomTree depths and the three CfsSubsetEval_X give identical values on 95-98% of its 881 rows, so the options did
               not take effect when OpenML computed them; the library rows we compare against are those values.
The sklearn stand-ins for Weka's trees / CFS are approximations; validate107.py measures every column against OpenML rows.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

LOG2 = np.log(2.0)


# ---------------------------------------------------------------------------------------------------------------- helpers
def _legacy_percentile(vals: np.ndarray, p: float) -> float:
    """commons-math3 Percentile (LEGACY estimation): pos = p (n + 1) / 100, linear interpolation, clamped to min / max."""
    v = np.sort(np.asarray(vals, dtype=float))
    n = len(v)
    if n == 0:
        return np.nan
    if n == 1:
        return float(v[0])
    pos = p * (n + 1) / 100.0
    if pos < 1:
        return float(v[0])
    if pos >= n:
        return float(v[-1])
    lo = int(np.floor(pos))
    d = pos - lo
    return float(v[lo - 1] + d * (v[lo] - v[lo - 1]))


def _aggregate(prefix_values: Dict[str, List[float]], meta: Dict[str, float], suffix: str):
    for name, vals in prefix_values.items():
        a = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
        keys = {"Mean": np.mean, "Min": np.min, "Max": np.max}
        for k, fn in keys.items():
            meta[f"{k}{name}{suffix}"] = float(fn(a)) if len(a) else np.nan
        for q, p in (("Quartile1", 25), ("Quartile2", 50), ("Quartile3", 75)):
            meta[f"{q}{name}{suffix}"] = _legacy_percentile(a, p) if len(a) else np.nan


def _entropy_counts(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    n = counts.sum()
    if n <= 0:
        return 0.0
    p = counts[counts > 0] / n
    return float(-(p * np.log(p)).sum() / LOG2)


def _codes_first_category(s: pd.Series) -> np.ndarray:
    """Nominal values as integer codes; a missing value becomes code 0 (the Java (int) cast of NaN in AttributeEntropy)."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        codes = s.cat.codes.to_numpy().astype(int)
    else:
        cats = sorted(s.dropna().astype(str).unique())
        idx = {c: i for i, c in enumerate(cats)}
        codes = np.array([idx.get(str(x), -1) if pd.notna(x) else -1 for x in s], dtype=int)
    codes[codes < 0] = 0
    return codes


# ---------------------------------------------------------------------------------------------------------------- C4.5 pruning
def _add_errs(N: float, e: float, cf: float) -> float:
    """weka.classifiers.trees.j48.Stats.addErrs."""
    from scipy.stats import norm
    if cf > 0.5:
        return 0.0
    if e < 1:
        base = N * (1 - cf ** (1.0 / N))
        if e == 0:
            return base
        return base + e * (_add_errs(N, 1.0, cf) - base)
    if e + 0.5 >= N:
        return max(N - e, 0.0)
    z = norm.ppf(1 - cf)
    f = (e + 0.5) / N
    r = (f + z * z / (2 * N) + z * np.sqrt(f / N - f * f / N + z * z / (4 * N * N))) / (1 + z * z / N)
    return r * N - e


class _PrunedTree:
    """sklearn entropy tree (min 2 per leaf) + C4.5 pessimistic subtree replacement at confidence cf (J48 -C cf)."""

    def __init__(self, cf: float, seed: int = 1):
        self.cf, self.seed = cf, seed

    def fit(self, X, y):
        from sklearn.tree import DecisionTreeClassifier
        self.t = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, random_state=self.seed).fit(X, y)
        self.classes_ = self.t.classes_
        tr = self.t.tree_
        counts = tr.value[:, 0, :] * tr.weighted_n_node_samples[:, None]  # sklearn >= 1.4 stores fractions
        self.counts = counts
        self.leaf = np.zeros(tr.node_count, dtype=bool)

        def prune(node) -> float:
            n = counts[node].sum()
            e_leaf = n - counts[node].max()
            est_leaf = e_leaf + _add_errs(n, e_leaf, self.cf)
            if tr.children_left[node] == -1:
                self.leaf[node] = True
                return est_leaf
            est_sub = prune(tr.children_left[node]) + prune(tr.children_right[node])
            if est_leaf <= est_sub + 0.1:
                self.leaf[node] = True
                return est_leaf
            return est_sub

        prune(0)
        return self

    def predict_proba(self, X):
        tr = self.t.tree_
        X = np.asarray(X, dtype=np.float32)
        out = np.zeros((len(X), len(self.classes_)))
        for i, x in enumerate(X):
            node = 0
            while not self.leaf[node]:
                node = tr.children_left[node] if x[tr.feature[node]] <= tr.threshold[node] else tr.children_right[node]
            c = self.counts[node]
            out[i] = c / c.sum() if c.sum() > 0 else 1.0 / len(c)
        return out


class _REPTree(_PrunedTree):
    """Weka REPTree default (no depth limit): entropy tree (min 2 per leaf) grown on 2 of 3 stratified folds (seed 1), reduced-error
    pruning on the third: a subtree becomes a leaf when its pruning-set errors are not lower than the leaf's."""

    def __init__(self, seed: int = 1):
        super().__init__(cf=0.25, seed=seed)

    def fit(self, X, y):
        from sklearn.model_selection import StratifiedKFold
        from sklearn.tree import DecisionTreeClassifier
        X = np.asarray(X, dtype=np.float32); y = np.asarray(y)
        _, cnt = np.unique(y, return_counts=True)
        if cnt.min() >= 3:
            grow, prune_idx = next(StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed).split(X, y))
        else:
            grow, prune_idx = np.arange(len(y)), np.arange(0)
        self.t = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, random_state=self.seed).fit(X[grow], y[grow])
        self.classes_ = self.t.classes_
        tr = self.t.tree_
        self.counts = tr.value[:, 0, :] * tr.weighted_n_node_samples[:, None]
        self.leaf = np.zeros(tr.node_count, dtype=bool)
        pc = np.zeros((tr.node_count, len(self.classes_)))
        if len(prune_idx):
            path = self.t.decision_path(X[prune_idx])
            yi = np.searchsorted(self.classes_, y[prune_idx])
            known = np.isin(y[prune_idx], self.classes_)
            for r in np.where(known)[0]:
                pc[path.indices[path.indptr[r]:path.indptr[r + 1]], yi[r]] += 1

        def prune(node) -> float:
            err_leaf = pc[node].sum() - pc[node][int(np.argmax(self.counts[node]))]
            if tr.children_left[node] == -1:
                self.leaf[node] = True
                return err_leaf
            err_sub = prune(tr.children_left[node]) + prune(tr.children_right[node])
            if err_leaf <= err_sub:
                self.leaf[node] = True
                return err_leaf
            return err_sub

        prune(0)
        return self


# ---------------------------------------------------------------------------------------------------------------- Naive Bayes
class _MixedNB:
    """Weka NaiveBayes stand-in: Gaussian per numeric attribute (missing ignored), Laplace frequencies per nominal attribute."""

    def __init__(self, num_idx, nom_idx):
        self.num_idx, self.nom_idx = num_idx, nom_idx

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        yi = np.searchsorted(self.classes_, y)
        self.logprior = np.log((np.bincount(yi, minlength=k) + 1.0) / (len(y) + k))
        self.g = []
        for j in self.num_idx:
            col = X[:, j].astype(float)
            params = []
            for c in range(k):
                v = col[(yi == c) & np.isfinite(col)]
                mu = v.mean() if len(v) else 0.0
                sd = v.std(ddof=1) if len(v) > 1 else 0.0
                params.append((mu, max(sd, 1e-6 if sd == 0 else sd)))
            rng = np.nanmax(col) - np.nanmin(col) if np.isfinite(col).any() else 1.0
            floor = max(rng / 6.0 / max(np.sqrt(len(col)), 1), 1e-6)  # Weka's default precision-based minimum std
            self.g.append([(mu, max(sd, floor)) for mu, sd in params])
        self.c = []
        for j in self.nom_idx:
            col = X[:, j].astype(int)
            m = int(col.max()) + 1 if len(col) else 1
            tab = np.ones((k, m))
            for c in range(k):
                vv = col[(yi == c) & (col >= 0)]
                tab[c] += np.bincount(vv, minlength=m)[:m]
            self.c.append(np.log(tab / tab.sum(axis=1, keepdims=True)))
        return self

    def predict_proba(self, X):
        k = len(self.classes_)
        jl = np.tile(self.logprior, (len(X), 1))
        for j, params in zip(self.num_idx, self.g):
            col = X[:, j].astype(float)
            ok = np.isfinite(col)
            for c, (mu, sd) in enumerate(params):
                jl[ok, c] += -0.5 * ((col[ok] - mu) / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)
        for j, tab in zip(self.nom_idx, self.c):
            col = X[:, j].astype(int)
            ok = (col >= 0) & (col < tab.shape[1])
            jl[ok] += tab[:, col[ok]].T
        jl -= jl.max(axis=1, keepdims=True)
        p = np.exp(jl)
        return p / p.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------------------------------------------- CFS
def _ent_rows(C: np.ndarray) -> np.ndarray:
    """Entropy (bits) of each row of a count matrix."""
    n = C.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(n > 0, C / n, 0.0)
        L = np.where(P > 0, np.log2(np.where(P > 0, P, 1.0)), 0.0)
    return -(P * L).sum(axis=1)


def _mdl_cuts(x: np.ndarray, y: np.ndarray) -> List[float]:
    """Fayyad-Irani MDL discretisation (weka.filters.supervised.attribute.Discretize default), vectorised split search."""
    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]
    k_all = int(y.max()) + 1 if len(y) else 1
    Y = np.eye(k_all)[y]
    cuts: List[float] = []
    stack = [(0, len(x))]
    while stack:
        lo, hi = stack.pop()
        n = hi - lo
        if n < 2:
            continue
        cum = np.cumsum(Y[lo:hi], axis=0)
        tot = cum[-1]
        valid = np.where(x[lo:hi - 1] != x[lo + 1:hi])[0]
        if not len(valid):
            continue
        left = cum[valid]
        right = tot - left
        nl = (valid + 1).astype(float)
        e = (nl * _ent_rows(left) + (n - nl) * _ent_rows(right)) / n
        b = int(np.argmin(e))
        i = valid[b]
        bl, br = left[b], right[b]
        h = _entropy_counts(tot)
        gain = h - e[b]
        kk = int((tot > 0).sum()); k1 = int((bl > 0).sum()); k2 = int((br > 0).sum())
        delta = np.log2(3 ** kk - 2) - (kk * h - k1 * _entropy_counts(bl) - k2 * _entropy_counts(br))
        if gain <= (np.log2(n - 1) + delta) / n:
            continue
        cuts.append((x[lo + i] + x[lo + i + 1]) / 2.0)
        stack += [(lo, lo + i + 1), (lo + i + 1, hi)]
    return sorted(cuts)


def _su(a: np.ndarray, b: np.ndarray) -> float:
    ha = _entropy_counts(np.unique(a, return_counts=True)[1])
    hb = _entropy_counts(np.unique(b, return_counts=True)[1])
    if ha + hb == 0:
        return 0.0
    joint = _entropy_counts(np.unique(a.astype(np.int64) * (int(b.max()) + 1) + b, return_counts=True)[1])
    return float(2.0 * (ha + hb - joint) / (ha + hb))


def _cfs_select(D: np.ndarray, y: np.ndarray) -> List[int]:
    """CfsSubsetEval (merit = k r_cf / sqrt(k + k (k-1) r_ff)) with BestFirst -D 1 -N 5 on discretised columns D (ints)."""
    p = D.shape[1]
    rcf = np.array([_su(D[:, j], y) for j in range(p)])
    cache = {}

    def rff(i, j):
        key = (min(i, j), max(i, j))
        if key not in cache:
            cache[key] = _su(D[:, i], D[:, j])
        return cache[key]

    def merit(S):
        if not S:
            return 0.0
        k = len(S)
        num = rcf[list(S)].sum()
        den = k + 2 * sum(rff(a, b) for ai, a in enumerate(S) for b in S[ai + 1:])
        return float(num / np.sqrt(den)) if den > 0 else 0.0

    open_list = [((), 0.0)]
    seen = {()}
    best, best_m, stale = (), 0.0, 0
    while open_list and stale < 5:
        open_list.sort(key=lambda t: -t[1])
        S, _ = open_list.pop(0)
        improved = False
        for j in range(p):
            if j in S:
                continue
            T = tuple(sorted(S + (j,)))
            if T in seen:
                continue
            seen.add(T)
            m = merit(list(T))
            open_list.append((T, m))
            if m > best_m + 1e-12:
                best, best_m, improved = T, m, True
        stale = 0 if improved else stale + 1
    return list(best)


# ---------------------------------------------------------------------------------------------------------------- landmarkers
def _encode(X: pd.DataFrame, num_cols, nom_cols):
    """Numeric as float (NaN kept), nominal as integer codes (-1 = missing)."""
    parts = [X[c].astype(float).to_numpy() for c in num_cols]
    for c in nom_cols:
        s = X[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            parts.append(s.cat.codes.to_numpy().astype(float))
        else:
            cats = sorted(s.dropna().astype(str).unique())
            idx = {v: i for i, v in enumerate(cats)}
            parts.append(np.array([idx.get(str(v), -1) if pd.notna(v) else -1 for v in s], dtype=float))
    return np.column_stack(parts) if parts else np.zeros((len(X), 0))


def _onehot_matrix(A: np.ndarray, n_num: int, train: np.ndarray, normalise: bool, nominal_scale: float = 1.0):
    """Numeric: median-imputed (from train), optionally min-max on train; nominal codes one-hot (missing = all zero)."""
    cols = []
    for j in range(A.shape[1]):
        col = A[:, j]
        if j < n_num:
            med = np.nanmedian(col[train]) if np.isfinite(col[train]).any() else 0.0
            c = np.where(np.isfinite(col), col, med)
            if normalise:
                lo, hi = c[train].min(), c[train].max()
                c = (c - lo) / (hi - lo) if hi > lo else c * 0.0
            cols.append(c[:, None])
        else:
            codes = col.astype(int)
            m = int(codes.max()) + 1 if codes.max() >= 0 else 0
            oh = np.zeros((len(col), max(m, 1)))
            ok = codes >= 0
            oh[np.where(ok)[0], codes[ok]] = nominal_scale
            cols.append(oh)
    return np.hstack(cols) if cols else np.zeros((A.shape[0], 1))


def _weighted_auc(y: np.ndarray, P: np.ndarray, classes: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    aucs, ws = [], []
    for c in classes:
        pos = (y == c)
        if pos.all() or not pos.any():
            continue
        aucs.append(roc_auc_score(pos.astype(int), P[:, int(c)]))
        ws.append(pos.sum())
    return float(np.average(aucs, weights=ws)) if aucs else np.nan


def _cv_pooled(make, A, n_num, y, k, folds, transform):
    """2-fold pooled predictions: P (n x k) of the model built by make() on the transformed training fold."""
    P = np.zeros((len(y), k))
    for tr, te in folds:
        Xtr, Xte = transform(A, tr, te)
        m = make().fit(Xtr, y[tr])
        p = m.predict_proba(Xte)
        full = np.zeros((len(te), k))
        full[:, np.asarray(m.classes_, dtype=int)] = p
        P[te] = full
    return P


def landmarkers(X: pd.DataFrame, y_enc: np.ndarray, num_cols, nom_cols, meta: Dict[str, float]):
    from sklearn.metrics import cohen_kappa_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    k = int(y_enc.max()) + 1
    counts = np.bincount(y_enc, minlength=k)
    names = (["DecisionStump", "NaiveBayes", "kNN1N", "J48.001.", "J48.0001.", "J48.00001.", "REPTreeDepth1", "REPTreeDepth2",
              "REPTreeDepth3", "RandomTreeDepth1", "RandomTreeDepth2", "RandomTreeDepth3", "CfsSubsetEval_DecisionStump",
              "CfsSubsetEval_NaiveBayes", "CfsSubsetEval_kNN1N"])
    if counts[counts > 0].min() < 2 or len(X) < 4:
        for n in names:
            for s in ("AUC", "ErrRate", "Kappa"):
                meta[f"{n}{s}".replace("..", ".")] = np.nan
        return
    folds = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=1).split(np.zeros(len(y_enc)), y_enc))
    A = _encode(X, num_cols, nom_cols)
    n_num = len(num_cols)
    p_all = max(A.shape[1], 1)
    oh = lambda norm, scale=1.0: (lambda A_, tr, te: (lambda M: (M[tr], M[te]))(_onehot_matrix(A_, n_num, tr, norm, scale)))  # noqa: E731
    raw = lambda A_, tr, te: (A_[tr], A_[te])  # noqa: E731
    nb_idx = (list(range(n_num)), list(range(n_num, A.shape[1])))

    def cfs_columns(A_, tr):
        D = np.zeros((len(tr), A_.shape[1]), dtype=np.int64)
        ytr = y_enc[tr]
        for j in range(A_.shape[1]):
            col = A_[tr, j]
            if j < n_num:
                ok = np.isfinite(col)
                cuts = _mdl_cuts(col[ok], ytr[ok]) if ok.sum() > 1 else []
                d = np.digitize(np.where(ok, col, 0.0), cuts) + 1
                D[:, j] = np.where(ok, d, 0)
            else:
                D[:, j] = col.astype(int) + 1
        sel = _cfs_select(D, ytr)
        return sel or list(range(A_.shape[1]))

    def run(name, make, transform, cfs=False):
        try:
            if cfs:
                P = np.zeros((len(y_enc), k))
                for tr, te in folds:
                    sel = cfs_columns(A, tr)
                    A_s = A[:, sel]
                    n_num_s = sum(1 for j in sel if j < n_num)
                    order = sorted(sel, key=lambda j: (j >= n_num, j))
                    A_s = A[:, order]
                    Xtr, Xte = transform(A_s, tr, te, n_num_s)
                    m = make(n_num_s, A_s.shape[1]).fit(Xtr, y_enc[tr])
                    p = m.predict_proba(Xte)
                    full = np.zeros((len(te), k)); full[:, np.asarray(m.classes_, dtype=int)] = p
                    P[te] = full
            else:
                P = _cv_pooled(make, A, n_num, y_enc, k, folds, transform)
            pred = P.argmax(axis=1)
            meta[f"{name}ErrRate"] = float((pred != y_enc).mean())
            meta[f"{name}Kappa"] = float(cohen_kappa_score(y_enc, pred))
            meta[f"{name}AUC"] = _weighted_auc(y_enc, P, np.arange(k))
        except Exception:  # noqa: BLE001  (OpenML: any exception -> the three values are null)
            for s in ("AUC", "ErrRate", "Kappa"):
                meta[f"{name}{s}"] = np.nan

    run("DecisionStump", lambda: DecisionTreeClassifier(max_depth=1, criterion="entropy", random_state=1), oh(False))
    run("NaiveBayes", lambda: _MixedNB(*nb_idx), raw)
    run("kNN1N", lambda: KNeighborsClassifier(n_neighbors=1), oh(True, 1 / np.sqrt(2)))
    # OpenML's table: the three J48 confidences, the three REPTree depths, the three RandomTree depths and the three CfsSubsetEval_X
    # are identical in >= 95% of its 881 rows (validate107 notes), i.e. the options did not take effect: Weka defaults are what ran.
    run("J48.001.", lambda: _PrunedTree(0.25), oh(False))
    run("REPTreeDepth1", lambda: _REPTree(), oh(False))
    p_oh = max(_onehot_matrix(A, n_num, np.arange(len(A)), False).shape[1], 1)
    run("RandomTreeDepth1", lambda: DecisionTreeClassifier(criterion="entropy", min_samples_leaf=1, random_state=1,
                                                           max_features=min(int(np.log2(p_oh)) + 1, p_oh)), oh(False))
    tf_oh = lambda norm, scale=1.0: (lambda A_, tr, te, nn: (lambda M: (M[tr], M[te]))(_onehot_matrix_n(A_, nn, tr, norm, scale)))  # noqa: E731
    run("CfsSubsetEval_DecisionStump", lambda nn, p: _PrunedTree(0.25), tf_oh(False), cfs=True)
    for s_ in ("AUC", "ErrRate", "Kappa"):
        for a, b in (("J48.0001.", "J48.001."), ("J48.00001.", "J48.001."), ("REPTreeDepth2", "REPTreeDepth1"), ("REPTreeDepth3", "REPTreeDepth1"),
                     ("RandomTreeDepth2", "RandomTreeDepth1"), ("RandomTreeDepth3", "RandomTreeDepth1"),
                     ("CfsSubsetEval_NaiveBayes", "CfsSubsetEval_DecisionStump"), ("CfsSubsetEval_kNN1N", "CfsSubsetEval_DecisionStump")):
            meta[f"{a}{s_}"] = meta.get(f"{b}{s_}", np.nan)


def _onehot_matrix_n(A, n_num, train, normalise, scale):
    return _onehot_matrix(A, n_num, train, normalise, scale)


# ---------------------------------------------------------------------------------------------------------------- main entry
def compute_107(X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    """All 107 columns for (X, y) in the rows' given order (AutoCorrelation uses that order)."""
    from sklearn.preprocessing import LabelEncoder
    X, y = pd.DataFrame(X).reset_index(drop=True), pd.Series(y).reset_index(drop=True)
    meta: Dict[str, float] = {}
    n, p = X.shape
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not isinstance(X[c].dtype, pd.CategoricalDtype)]
    nom_cols = [c for c in X.columns if c not in num_cols]
    y_enc = LabelEncoder().fit_transform(y.astype(str))
    k = int(y_enc.max()) + 1 if n else 0
    cc = np.bincount(y_enc, minlength=k) if n else np.zeros(0)

    # simple (class counts as a nominal feature)
    meta["NumberOfInstances"] = n
    meta["NumberOfFeatures"] = p + 1
    meta["NumberOfNumericFeatures"] = len(num_cols)
    meta["NumberOfSymbolicFeatures"] = len(nom_cols) + 1
    meta["NumberOfBinaryFeatures"] = int(sum(X[c].nunique(dropna=True) == 2 for c in nom_cols) + (k == 2))
    meta["PercentageOfNumericFeatures"] = 100.0 * len(num_cols) / (p + 1)
    meta["PercentageOfSymbolicFeatures"] = 100.0 * (len(nom_cols) + 1) / (p + 1)
    meta["PercentageOfBinaryFeatures"] = 100.0 * meta["NumberOfBinaryFeatures"] / (p + 1)
    meta["Dimensionality"] = (p + 1) / max(n, 1)
    miss = X.isna()
    meta["NumberOfMissingValues"] = int(miss.to_numpy().sum())
    meta["NumberOfInstancesWithMissingValues"] = int(miss.any(axis=1).sum())
    meta["PercentageOfMissingValues"] = 100.0 * meta["NumberOfMissingValues"] / max((p + 1) * n, 1)
    meta["PercentageOfInstancesWithMissingValues"] = 100.0 * meta["NumberOfInstancesWithMissingValues"] / max(n, 1)
    meta["NumberOfClasses"] = int((cc > 0).sum())
    meta["MajorityClassSize"] = int(cc.max()) if k else np.nan
    meta["MinorityClassSize"] = int(cc[cc > 0].min()) if k else np.nan
    meta["MajorityClassPercentage"] = 100.0 * cc.max() / n if k else np.nan
    meta["MinorityClassPercentage"] = 100.0 * cc[cc > 0].min() / n if k else np.nan
    # OpenML counts the (nominal) class among the nominal attributes here: with no nominal predictor Min = Max = Mean = the number
    # of classes and Stdv = 0 (validate107: 27/27 datasets); with nominal predictors Max 21/21, Min 20/21, Mean 20/21 agree this way.
    distinct = np.append(X[nom_cols].nunique(dropna=True).to_numpy(dtype=float), float(meta["NumberOfClasses"]))
    meta["MaxNominalAttDistinctValues"] = float(distinct.max())
    meta["MinNominalAttDistinctValues"] = float(distinct.min())
    meta["MeanNominalAttDistinctValues"] = float(distinct.mean())
    meta["StdvNominalAttDistinctValues"] = float(distinct.std(ddof=1)) if len(distinct) > 1 else 0.0
    meta["AutoCorrelation"] = float((n - 1 - int((y_enc[1:] != y_enc[:-1]).sum())) / (n - 1)) if n > 1 else 1.0

    # statistical (numeric attributes)
    vals = {"Means": [], "StdDev": [], "Kurtosis": [], "Skewness": []}
    for c in num_cols:
        x = X[c].astype(float).to_numpy()
        x = x[np.isfinite(x)]
        m = len(x)
        if m == 0:
            continue
        mu = x.mean()
        vals["Means"].append(mu)
        sd = x.std(ddof=1) if m > 1 else np.nan
        vals["StdDev"].append(sd)
        if m > 2 and sd > 0:
            z = (x - mu) / sd
            vals["Skewness"].append(m / ((m - 1) * (m - 2)) * (z ** 3).sum())
        if m > 3 and sd > 0:
            z = (x - mu) / sd
            vals["Kurtosis"].append(m * (m + 1) / ((m - 1) * (m - 2) * (m - 3)) * (z ** 4).sum() - 3 * (m - 1) ** 2 / ((m - 2) * (m - 3)))
    if num_cols:
        _aggregate(vals, meta, "OfNumericAtts")
    else:
        for name in vals:
            for s in ("Mean", "Min", "Max", "Quartile1", "Quartile2", "Quartile3"):
                meta[f"{s}{name}OfNumericAtts"] = np.nan

    # information theoretic (nominal non-class attributes, log2)
    h_c = _entropy_counts(cc)
    meta["ClassEntropy"] = h_c
    ents, mis = [], []
    for c in nom_cols:
        a = _codes_first_category(X[c])
        ents.append(_entropy_counts(np.bincount(a)))
        cond = 0.0
        for v in np.unique(a):
            sel = a == v
            cond += sel.sum() / n * _entropy_counts(np.bincount(y_enc[sel], minlength=k))
        mis.append(round(h_c - cond, 14))
    if nom_cols:
        _aggregate({"AttributeEntropy": ents, "MutualInformation": mis}, meta, "")
        mean_mi, mean_h = float(np.mean(mis)), float(np.mean(ents))
        meta["EquivalentNumberOfAtts"] = h_c / mean_mi if mean_mi > 0 else np.nan
        meta["MeanNoiseToSignalRatio"] = (mean_h - mean_mi) / mean_mi if mean_mi > 0 else np.nan
    else:
        for name in ("AttributeEntropy", "MutualInformation"):
            for s in ("Mean", "Min", "Max", "Quartile1", "Quartile2", "Quartile3"):
                meta[f"{s}{name}"] = np.nan
        meta["EquivalentNumberOfAtts"] = meta["MeanNoiseToSignalRatio"] = np.nan

    landmarkers(X, y_enc, num_cols, nom_cols, meta)
    # OpenML's column names have no trailing dot ('J48.001.AUC' -> written as such by OpenML: J48.001.AUC)
    return {k_.replace("..", "."): v for k_, v in meta.items()}


# Columns computed but left missing for the query (imputed downstream with the library mean), because they do not reproduce
# OpenML's values well enough by the rule written before measuring (r1_prof/meta107/VALIDATE.md, validate107.py).
NOT_REPRODUCED: tuple = ()


def compute_metafeatures(X: pd.DataFrame, y: pd.Series, seed: int = 42) -> Dict[str, Any]:
    """The 107 OpenML meta-features of (X, y), rows in their given order (see compute_107). `seed` is kept for the call
    signature only: OpenML's landmarkers use a fixed 2-fold CV with seed 1, so the value does not depend on the split seed."""
    meta: Dict[str, Any] = dict(compute_107(X, y))
    for col in NOT_REPRODUCED:
        meta[col] = np.nan
    return meta


# ---------------------------------------------------------------------------------------------------------------- v1

_UNCOMPUTED_COLUMNS_V1 = (
    "CfsSubsetEval_DecisionStumpAUC", "CfsSubsetEval_DecisionStumpErrRate",
    "CfsSubsetEval_DecisionStumpKappa", "CfsSubsetEval_NaiveBayesAUC",
    "CfsSubsetEval_NaiveBayesErrRate", "CfsSubsetEval_NaiveBayesKappa",
    "CfsSubsetEval_kNN1NAUC", "CfsSubsetEval_kNN1NErrRate", "CfsSubsetEval_kNN1NKappa",
    "J48.00001.AUC", "J48.00001.ErrRate", "J48.00001.Kappa",
    "J48.0001.AUC", "J48.0001.ErrRate", "J48.0001.Kappa",
    "J48.001.AUC", "J48.001.ErrRate", "J48.001.Kappa",
    "REPTreeDepth1AUC", "REPTreeDepth1ErrRate", "REPTreeDepth1Kappa",
    "REPTreeDepth2AUC", "REPTreeDepth2ErrRate", "REPTreeDepth2Kappa",
    "REPTreeDepth3AUC", "REPTreeDepth3ErrRate", "REPTreeDepth3Kappa",
    "RandomTreeDepth1AUC", "RandomTreeDepth1ErrRate", "RandomTreeDepth1Kappa",
    "RandomTreeDepth2AUC", "RandomTreeDepth2ErrRate", "RandomTreeDepth2Kappa",
    "RandomTreeDepth3AUC", "RandomTreeDepth3ErrRate", "RandomTreeDepth3Kappa",
    "AutoCorrelation",
)


def compute_metafeatures_v1(X: pd.DataFrame, y: pd.Series, seed: int = 42) -> Dict[str, Any]:
    """The query meta-features before 2026-12-16 (query_metafeatures mode "non_test_v1"): 31 of the 107 columns at most;
    landmarkers by 10-fold CV with the split seed; every other column missing, i.e. the library mean after imputation."""
    from scipy.stats import entropy
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline as SkPipeline
    from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
    from sklearn.tree import DecisionTreeClassifier

    X, y = pd.DataFrame(X).copy(), pd.Series(y).copy()
    meta: Dict[str, Any] = {}
    n_instances, n_predictors = X.shape
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    symbolic_cols = X.select_dtypes(exclude=[np.number]).columns

    # As in OpenML: the class is a nominal attribute and counts among the features, even when it
    # arrives label-encoded as integers; "binary" means a nominal attribute with two values.
    n_features = n_predictors + 1
    n_numeric = len(numeric_cols)
    n_symbolic = len(symbolic_cols) + 1

    meta["NumberOfInstances"] = n_instances
    meta["NumberOfFeatures"] = n_features
    meta["NumberOfNumericFeatures"] = n_numeric
    meta["NumberOfSymbolicFeatures"] = n_symbolic
    meta["NumberOfBinaryFeatures"] = int(
        sum(X[c].nunique(dropna=True) == 2 for c in symbolic_cols) + (1 if y.nunique(dropna=True) == 2 else 0)
    )
    meta["PercentageOfNumericFeatures"] = 100.0 * n_numeric / max(n_features, 1)
    meta["PercentageOfSymbolicFeatures"] = 100.0 * n_symbolic / max(n_features, 1)
    meta["PercentageOfBinaryFeatures"] = 100.0 * meta["NumberOfBinaryFeatures"] / max(n_features, 1)
    meta["Dimensionality"] = n_features / max(n_instances, 1)

    n_missing = int(X.isna().sum().sum())
    n_inst_missing = int(X.isna().any(axis=1).sum())
    meta["NumberOfMissingValues"] = n_missing
    meta["NumberOfInstancesWithMissingValues"] = n_inst_missing
    meta["PercentageOfMissingValues"] = 100.0 * n_missing / max(n_instances * n_predictors, 1)
    meta["PercentageOfInstancesWithMissingValues"] = 100.0 * n_inst_missing / max(n_instances, 1)

    y_enc = LabelEncoder().fit_transform(y)
    class_counts = np.bincount(y_enc)
    probs = class_counts / class_counts.sum()
    meta["NumberOfClasses"] = len(class_counts)
    meta["MajorityClassSize"] = int(class_counts.max())
    meta["MinorityClassSize"] = int(class_counts.min())
    meta["MajorityClassPercentage"] = 100.0 * float(probs.max())
    meta["MinorityClassPercentage"] = 100.0 * float(probs.min())
    meta["ClassEntropy"] = float(entropy(probs, base=2))  # OpenML reports entropy in bits

    if len(symbolic_cols) > 0:
        distinct = X[symbolic_cols].nunique(dropna=True)
        meta["MaxNominalAttDistinctValues"] = float(distinct.max())
        meta["MinNominalAttDistinctValues"] = float(distinct.min())
        meta["MeanNominalAttDistinctValues"] = float(distinct.mean())
        meta["StdvNominalAttDistinctValues"] = float(distinct.std())
    else:
        for k in ("Max", "Min", "Mean", "Stdv"):
            meta[f"{k}NominalAttDistinctValues"] = np.nan

    # Landmarkers as OpenML computes them with Weka: 10-fold CV, attributes normalised for kNN.
    n_splits = int(min(10, np.min(class_counts))) if len(class_counts) else 0
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

        def make_preprocessor(normalise: bool) -> ColumnTransformer:
            numeric = (SkPipeline([("imp", SimpleImputer(strategy="median")), ("scale", MinMaxScaler())])
                       if normalise else SimpleImputer(strategy="median"))
            return ColumnTransformer(
                [
                    ("num", numeric, numeric_cols),
                    (
                        "cat",
                        SkPipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                        symbolic_cols,
                    ),
                ],
                remainder="drop",
            )

        def eval_model(model, normalise: bool):
            aucs, accs, kappas = [], [], []
            for tr, te in cv.split(X, y_enc):
                pipe = SkPipeline([("prep", make_preprocessor(normalise)), ("mdl", model)])
                pipe.fit(X.iloc[tr], y_enc[tr])
                preds = pipe.predict(X.iloc[te])
                accs.append(accuracy_score(y_enc[te], preds))
                kappas.append(cohen_kappa_score(y_enc[te], preds))
                aucs.append(
                    roc_auc_score(y_enc[te], pipe.predict_proba(X.iloc[te])[:, 1])
                    if len(np.unique(y_enc)) == 2 else np.nan
                )
            with np.errstate(invalid="ignore"):
                auc = float(np.nanmean(aucs)) if not np.all(np.isnan(aucs)) else np.nan
            return auc, float(1.0 - np.nanmean(accs)), float(np.nanmean(kappas))

        for prefix, model, normalise in (
            ("DecisionStump", DecisionTreeClassifier(max_depth=1, random_state=seed), False),
            ("NaiveBayes", GaussianNB(), False),
            ("kNN1N", KNeighborsClassifier(n_neighbors=1), True),
        ):
            try:
                auc, err, kap = eval_model(model, normalise)
            except Exception:
                auc = err = kap = np.nan
            meta[f"{prefix}AUC"] = auc
            meta[f"{prefix}ErrRate"] = err
            meta[f"{prefix}Kappa"] = kap
    else:
        for prefix in ("DecisionStump", "NaiveBayes", "kNN1N"):
            for suffix in ("AUC", "ErrRate", "Kappa"):
                meta[f"{prefix}{suffix}"] = np.nan

    for col in _UNCOMPUTED_COLUMNS_V1:
        meta.setdefault(col, np.nan)
    return meta


def lookup_or_compute(dataset_id: str, table: pd.DataFrame, X: Optional[pd.DataFrame] = None, y: Optional[pd.Series] = None) -> Dict[str, Any]:
    try:
        return table.loc[[dataset_id]].iloc[0].to_dict()
    except KeyError:
        if X is None or y is None:
            raise KeyError(f"{dataset_id!r} is not in the metafeature table and no X/y was given to compute it")
        return compute_metafeatures(X, y)


QUERY_METAFEATURE_MODES = ("non_test", "non_test_v1", "lookup")


def query_metafeatures(
    mode: str, dataset_id: str, table: pd.DataFrame,
    X_full: pd.DataFrame, y_full: pd.Series, X_non_test: pd.DataFrame, y_non_test: pd.Series, seed: int = 42,
) -> Dict[str, Any]:
    """m(D_new) for retrieval.

    non_test:    computed from the training and validation rows only (pass them in their original order: AutoCorrelation
                 reads it), so no test row or label reaches retrieval; compute_metafeatures, the 107 OpenML columns.
    non_test_v1: the same rows, compute_metafeatures_v1 (before 2026-12-16).
    lookup:   the precomputed OpenML row for the dataset (computed on the full dataset), else
              computed on the full dataset; the behaviour of earlier versions.
    """
    if mode == "non_test":
        return compute_metafeatures(X_non_test, y_non_test, seed=seed)
    if mode == "non_test_v1":
        return compute_metafeatures_v1(X_non_test, y_non_test, seed=seed)
    if mode == "lookup":
        return lookup_or_compute(dataset_id, table, X_full, y_full)
    raise ValueError(f"unknown query_metafeatures mode {mode!r}; expected one of {QUERY_METAFEATURE_MODES}")


def load_table(path: str) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)
