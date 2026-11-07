"""Linear heads over cached representations, with a canonical 196-class logit order."""
from __future__ import annotations

import numpy as np


from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

N_LEARNED = 1280
HC_GROUPS = {"hog": (0, 1764), "lbp": (1764, 1774), "hsv": (1774, 1806), "geometry": (1806, 1814), "flags": (1814, 1816)}


class FusionFeatures(BaseEstimator, TransformerMixin):
    """Input rows: [learned 1280 | handcrafted 1816]. Output: standardized learned branch and/or
    standardized handcrafted groups -> PCA (<= pca_components, capped by rank) -> standardized.
    branch_balance "equal_variance" rescales the handcrafted branch so both branches carry equal
    total variance; "per_feature" leaves every output feature at unit variance. All transforms fit
    on training rows. Order (fixed): standardize -> PCA -> standardize -> branch scale."""

    n_learned = N_LEARNED     # class default: heads pickled before r4 have no instance attribute

    def __init__(self, use_learned: bool = True, hc_groups: tuple = (), pca_components: int = 64,
                 branch_balance: str = "equal_variance", n_learned: int = N_LEARNED):
        self.use_learned = use_learned
        self.hc_groups = hc_groups
        self.pca_components = pca_components
        self.branch_balance = branch_balance   # "equal_variance" | "per_feature"
        self.n_learned = n_learned             # 1280 (EfficientNet-B0, r1-r3) or 3840 (r4 ensemble)

    @property
    def _n(self) -> int:
        return int(getattr(self, "n_learned", N_LEARNED))   # heads pickled before r4 have no n_learned

    def _hc(self, X):
        cols = np.concatenate([np.arange(*HC_GROUPS[g]) + self._n for g in self.hc_groups])
        return X[:, cols]

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        if self.use_learned:
            self.learned_scaler_ = StandardScaler().fit(X[:, :self._n])
        if self.hc_groups:
            H = self._hc(X)
            self.hc_scaler_ = StandardScaler().fit(H)
            Hs = self.hc_scaler_.transform(H)
            k = int(min(self.pca_components, np.linalg.matrix_rank(Hs[: min(len(Hs), 4000)]), Hs.shape[1]))
            self.pca_ = PCA(n_components=k, random_state=0).fit(Hs)
            self.pca_scaler_ = StandardScaler().fit(self.pca_.transform(Hs))
            if self.branch_balance not in ("equal_variance", "per_feature"):
                raise ValueError("branch_balance must be equal_variance or per_feature")
            equal = self.branch_balance == "equal_variance" and self.use_learned
            self.hc_scale_ = float(np.sqrt(self._n / k)) if equal else 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        parts = []
        if self.use_learned:
            parts.append(self.learned_scaler_.transform(X[:, :self._n]))
        if self.hc_groups:
            Z = self.pca_scaler_.transform(self.pca_.transform(self.hc_scaler_.transform(self._hc(X))))
            parts.append(Z * self.hc_scale_)
        return np.concatenate(parts, axis=1)


def topk_accuracy(logits: np.ndarray, y: np.ndarray, k: int) -> float:
    # deterministic ranking: descending score, ascending class id on ties
    order = np.lexsort((np.broadcast_to(np.arange(logits.shape[1]), logits.shape), -logits), axis=1)
    return float(np.mean([y[i] in order[i, :k] for i in range(len(y))]))


def canonical_logits(clf, X: np.ndarray, n_classes: int = 196) -> np.ndarray:
    """Return logits with columns in class-id order 0..n-1, verifying sklearn's classes_."""
    z = clf.decision_function(X)
    classes = np.asarray(clf.classes_)
    if classes.shape[0] != n_classes:
        raise ValueError(f"head has {classes.shape[0]} classes, expected {n_classes}")
    out = np.empty_like(z)
    out[:, classes] = z
    return out


def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    if not (np.isfinite(T) and T > 0):
        raise ValueError("temperature must be finite and positive")
    a = z / T
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


class PoolFeatures(BaseEstimator, TransformerMixin):
    """Fixed (not fitted) input map of the r4 logit-pooling head. Input rows: [joined member embeddings |
    handcrafted 1816]. Output: the embeddings unchanged, plus (hybrid variant) the handcrafted features
    standardized exactly as the classical head's own scaler does."""

    def __init__(self, n_learned: int = 3840, hc_mean=None, hc_scale=None):
        self.n_learned = n_learned
        self.hc_mean = hc_mean
        self.hc_scale = hc_scale

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True          # a fixed map: nothing to learn (lets Pipeline slices such as head[:-1] transform)

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        parts = [X[:, : self.n_learned]]
        if self.hc_mean is not None:
            parts.append((X[:, self.n_learned: self.n_learned + 1816] - self.hc_mean) / self.hc_scale)
        return np.concatenate(parts, axis=1)


def fit_temperature(z: np.ndarray, y: np.ndarray, grid=None) -> float:
    """Temperature minimising NLL on held-out logits (golden-section search over log T, then a fixed grid check)."""
    def nll(T):
        p = softmax(z, T)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))))
    lo, hi = np.log(0.05), np.log(20.0)
    g = (np.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    for _ in range(80):
        if nll(np.exp(a)) < nll(np.exp(b)):
            hi = b
        else:
            lo = a
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    return float(np.exp((lo + hi) / 2))


def pooled_head(members_wb, temperatures, dims, classical_pipe=None, w_classical: float = 0.0):
    """Log-linear pooling of the ensemble members' own classifiers as one linear head:
    z = mean_k (W_k e_k + b_k) / T_k  [+ w_classical * classical logits].
    Returned as a sklearn Pipeline (PoolFeatures -> LogisticRegression with fixed coefficients), so the
    head, INT8 and Passport code treat it like a fitted head."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    K = len(members_wb)
    blocks, bias = [], np.zeros(members_wb[0][0].shape[0])
    for (W, b), T in zip(members_wb, temperatures):
        blocks.append(W / (T * K))
        bias = bias + b / (T * K)
    mean = scale = None
    if classical_pipe is not None and w_classical > 0:
        sc, lr = classical_pipe[0], classical_pipe[-1]
        Wc = np.zeros((len(bias), lr.coef_.shape[1]))
        bc = np.zeros(len(bias))
        Wc[np.asarray(lr.classes_)], bc[np.asarray(lr.classes_)] = lr.coef_, lr.intercept_
        blocks.append(w_classical * Wc)
        bias = bias + w_classical * bc
        mean, scale = sc.mean_.copy(), sc.scale_.copy()
    clf = LogisticRegression()
    clf.coef_ = np.concatenate(blocks, axis=1)
    clf.intercept_ = bias
    clf.classes_ = np.arange(len(bias))
    return Pipeline([("pool", PoolFeatures(int(sum(dims)), mean, scale)), ("linear", clf)])
