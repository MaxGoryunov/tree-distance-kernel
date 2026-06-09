"""
tree_distance_kernel.py
=======================
Scikit-learn compatible kernel regression/classification classes based on
distances constructed from an Extremely Randomized Forest.

Distance metrics:
    'mismatch'    — fraction of trees where points fall into different leaves
    'path'        — max_depth − depth(LCA); 0 if in the same leaf
    'reciprocal'  — 1 / (1 + depth(LCA)); 0 if in the same leaf
    'rotated'     — Euclidean distance in the space of "rotated" leaves
    'precomputed' — user provides the kernel matrix directly

Mixed kernel:
    K(x, y) = exp(−[alpha·L(x,y)/h + (1−alpha)·f(x,y)/r ])

    L — Euclidean (L2) or L1 distance in the original feature space
    f — tree-based distance (one of the four metrics above)

Prediction: Nadaraya–Watson regression/classification.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform

from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.multiclass import unique_labels

# --- helper functions for working with trees ---


def _get_leaf_indices(tree):
    cl = tree.children_left
    cr = tree.children_right
    return np.array([i for i in range(tree.node_count)
                     if cl[i] == -1 and cr[i] == -1])


def _trace_binary_path(tree, sample_leaf_index):
    cl, cr = tree.children_left, tree.children_right
    search = sample_leaf_index
    path = []
    while True:
        i = np.where(cl == search)[0]
        if i.size:
            path.append(0)
        else:
            i = np.where(cr == search)[0]
            path.append(1)
        i = i[0]
        if i == 0:
            break
        search = i
    return np.array(path[::-1], dtype=np.int8)


def _pad_paths(paths):
    max_len = max(len(p) for p in paths)
    return np.array([np.pad(p, (0, max_len - len(p))) for p in paths])


# --- pairwise distances among leaves of the same tree ---

def _path_leaf_dists(tree_obj):
    """
    max_depth_in_tree − depth(LCA).
    Returns (matrix n_leaves * n_leaves, dict leaf_node_id -> row_index).
    """
    leaf_ids = _get_leaf_indices(tree_obj)
    paths = _pad_paths([_trace_binary_path(tree_obj, lid) for lid in leaf_ids])
    n = len(paths)
    lind_map = {lid: i for i, lid in enumerate(leaf_ids)}
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            x, y = paths[i], paths[j]
            diff = np.where(x != y)[0]
            d = len(x) - diff[0] if diff.size else 0
            D[i, j] = D[j, i] = d
    return D, lind_map


def _reciprocal_leaf_dists(tree_obj):
    """
    1 / (1 + depth(LCA)).
    Returns (matrix, dict).
    """
    leaf_ids = _get_leaf_indices(tree_obj)
    paths = _pad_paths([_trace_binary_path(tree_obj, lid) for lid in leaf_ids])
    n = len(paths)
    lind_map = {lid: i for i, lid in enumerate(leaf_ids)}
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            x, y = paths[i], paths[j]
            diff = np.where(x != y)[0]
            d = 1.0 / (1 + diff[0]) if diff.size else 0.0
            D[i, j] = D[j, i] = d
    return D, lind_map


def _rotated_leaf_dists(estimator):
    """
    Euclidean distance in the space of rotated leaves.
    Returns (matrix, dict).
    """
    coords_dict = _tree_to_coordinates(estimator)
    leaf_ids = list(coords_dict.keys())
    lind_map = {lid: i for i, lid in enumerate(leaf_ids)}
    coords = np.array([coords_dict[lid] for lid in leaf_ids])
    D = squareform(pdist(coords, metric='euclidean'))
    return D, lind_map


def _tree_to_coordinates(tree):
    """
    Coordinate representation of leaves (rotated leaves).
    Leaves from different subtrees of a node are rotated in relation to each
    other so that distances among leaves inside the subtree are less than
    distances among leaves from different subtrees.
    """
    cl = tree.tree_.children_left
    cr = tree.tree_.children_right

    def traverse(node):
        if cl[node] == cr[node]:
            return [(node, np.array([0], dtype=np.float64))]
        left_res = traverse(cl[node])
        right_res = traverse(cr[node])
        is_left_leaf  = (cl[cl[node]] == cr[cl[node]])
        is_right_leaf = (cl[cr[node]] == cr[cr[node]])
        if is_left_leaf and is_right_leaf:
            lid, _ = left_res[0]
            rid, _ = right_res[0]
            return [(lid, np.array([-1.0])), (rid, np.array([1.0]))]
        left_dim  = left_res[0][1].shape[0]  if left_res  else 0
        right_dim = right_res[0][1].shape[0] if right_res else 0
        updated_left = []
        for nid, coords in left_res:
            new = np.concatenate([coords, [-1.0], np.zeros(right_dim)])
            updated_left.append((nid, new))
        updated_right = []
        for nid, coords in right_res:
            new = np.concatenate([np.zeros(left_dim), [1.0], coords])
            updated_right.append((nid, new))
        return updated_left + updated_right

    return dict(traverse(0))


# ---------------------------------------------------------------------------
# Main function for computing forest-based pairwise distances
# ---------------------------------------------------------------------------

def _tree_pairwise_distances(forest, metric: str,
                              X_query: np.ndarray,
                              X_train: np.ndarray) -> np.ndarray:
    """
    Returns matrix (n_query, n_train) of forest-based distances.

    Parameters
    ----------
    forest  : sklearn forest
    metric  : 'mismatch' | 'path' | 'reciprocal' | 'rotated'
    X_query : (n_query, n_features)
    X_train : (n_train, n_features)
    """
    n_query = X_query.shape[0]
    n_train = X_train.shape[0]
    estimators = forest.estimators_

    if metric == 'mismatch':
        D = np.zeros((n_query, n_train), dtype=np.float64)
        for est in estimators:
            lq = est.apply(X_query)   # (n_query,)
            lt = est.apply(X_train)   # (n_train,)
            D += (lq[:, None] != lt[None, :]).astype(np.float64)
        D /= len(estimators)
        return D

    _leaf_dist_fn = {
        'path':       _path_leaf_dists,
        'reciprocal': _reciprocal_leaf_dists,
        'rotated':    _rotated_leaf_dists,
    }[metric]

    D = np.zeros((n_query, n_train), dtype=np.float64)
    for est in estimators:
        leaf_D, lind_map = _leaf_dist_fn(est)
        lq = est.apply(X_query)  
        lt = est.apply(X_train)  
        row_q = np.array([lind_map[l] for l in lq]) 
        row_t = np.array([lind_map[l] for l in lt]) 
        D += leaf_D[np.ix_(row_q, row_t)]
    D /= len(estimators)
    return D


# ---------------------------------------------------------------------------
# Kernel matrix computation
# ---------------------------------------------------------------------------

def _compute_kernel(X_query: np.ndarray,
                    X_train: np.ndarray,
                    forest,
                    metric: str,
                    alpha: float,
                    h: float,
                    r: float,
                    flat_metric: str = 'euclidean') -> np.ndarray:
    """
    K(x, y) = exp(−[ alpha·L(x,y)/h + (1−alpha)·f(x,y)/r ])

    flat_metric : 'euclidean' | 'cityblock'  (passed to cdist)
    """
    L = cdist(X_query, X_train, metric=flat_metric)  
    f = _tree_pairwise_distances(forest, metric, X_query, X_train)

    exponent = alpha * L / h + (1.0 - alpha) * f / r
    return np.exp(-exponent)


# ---------------------------------------------------------------------------
# Nadaraya-Watson regression
# ---------------------------------------------------------------------------

def _nadaraya_watson(K: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """
    Predictions based on Nadaraya-Watson regression.

    Parameters
    ----------
    K       : (n_query, n_train) — kernel matrix
    y_train : (n_train,) or (n_train, n_outputs)

    Returns
    -------
    predictions : (n_query,) or (n_query, n_outputs)
    """
    w = K / (K.sum(axis=1, keepdims=True) + 1e-300) 
    pred = w @ y_train
    nan_rows = np.isnan(pred).any(axis=-1) if pred.ndim > 1 else np.isnan(pred)
    if nan_rows.any():
        mean_y = y_train.mean(axis=0)
        pred[nan_rows] = mean_y
    return pred


# ===========================================================================
# TreeDistanceKernelRegressor
# ===========================================================================

class TreeDistanceKernelRegressor(BaseEstimator, RegressorMixin):
    """
    Nadaraya–Watson regressor with a kernel constructed from
    distances in a random forest.

    Parameters
    ----------
    forest : sklearn ensemble estimator
        Ensemble estimator (ExtraTreesRegressor, RandomForestRegressor, etc.).
        Will be trained during fit() call.
    metric : {'mismatch', 'path', 'reciprocal', 'rotated', 'precomputed'}
        Tree-based distance metric.
        When 'precomputed', the user provides the kernel matrix directly to fit/predict.
    alpha : float, default=0.5
        Mixing coefficient (0 — trees only, 1 — Euclidean/L1 only).
    h : float, default=1.0
        Bandwidth for the Euclidean/L1 part of the kernel.
    r : float, default=1.0
        Bandwidth for the tree-based part of the kernel.
    flat_metric : {'euclidean', 'cityblock'}, default='euclidean'
        Metric in the original feature space (L2 or L1).
    """

    def __init__(
        self,
        forest=None,
        metric: str = 'mismatch',
        alpha: float = 0.5,
        h: float = 1.0,
        r: float = 1.0,
        flat_metric: str = 'euclidean',
    ):
        self.forest = forest
        self.metric = metric
        self.alpha = alpha
        self.h = h
        self.r = r
        self.flat_metric = flat_metric

    # ------------------------------------------------------------------

    def fit(self, X, y):
        """
        Train the forest and store training data.

        When metric='precomputed':
            X — kernel matrix (n_train, n_train),
            y — target values (n_train,).
        """
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)

        if self.metric == 'precomputed':
            # X is already a kernel matrix
            self.K_train_ = X
            self.y_train_ = y
            self.n_features_in_ = None
        else:
            if self.forest is None:
                raise ValueError(
                    "The `forest` parameter cannot be None when metric != 'precomputed'."
                )
            self.forest_ = clone(self.forest)
            self.forest_.fit(X, y)
            self.X_train_ = X
            self.y_train_ = y
            self.n_features_in_ = X.shape[1]

        return self

    # ------------------------------------------------------------------

    def predict(self, X):
        """
        Predict values.

        When metric='precomputed':
            X — kernel matrix (n_test, n_train).
        """
        check_is_fitted(self)
        X = np.asarray(X, dtype=np.float64)

        if self.metric == 'precomputed':
            K = X   # (n_test, n_train)
        else:
            K = _compute_kernel(
                X_query=X,
                X_train=self.X_train_,
                forest=self.forest_,
                metric=self.metric,
                alpha=self.alpha,
                h=self.h,
                r=self.r,
                flat_metric=self.flat_metric,
            )

        return _nadaraya_watson(K, self.y_train_)


# ===========================================================================
# TreeDistanceKernelClassifier
# ===========================================================================

class TreeDistanceKernelClassifier(BaseEstimator, ClassifierMixin):
    """
    Nadaraya–Watson classifier with a kernel constructed from
    distances in a random forest.

    Parameters
    ----------
    forest : sklearn ensemble estimator
        Ensemble estimator (ExtraTreesClassifier, RandomForestClassifier, etc.).
        Will be trained during fit() call.
    metric : {'mismatch', 'path', 'reciprocal', 'rotated', 'precomputed'}
        Tree-based distance metric.
        When 'precomputed', the user provides the kernel matrix directly to fit/predict.
    alpha : float, default=0.5
        Mixing coefficient.
    h : float, default=1.0
        Bandwidth for the Euclidean/L1 part of the kernel.
    r : float, default=1.0
        Bandwidth for the tree-based part of the kernel.
    flat_metric : {'euclidean', 'cityblock'}, default='euclidean'
        Metric in the original feature space.
    """

    def __init__(
        self,
        forest=None,
        metric: str = 'mismatch',
        alpha: float = 0.5,
        h: float = 1.0,
        r: float = 1.0,
        flat_metric: str = 'euclidean',
    ):
        self.forest = forest
        self.metric = metric
        self.alpha = alpha
        self.h = h
        self.r = r
        self.flat_metric = flat_metric

    # ------------------------------------------------------------------

    def fit(self, X, y):
        """
        Train the forest and store training data.

        When metric='precomputed':
            X — kernel matrix (n_train, n_train),
            y — OHE matrix (n_train, n_classes) or label vector (n_train,).

        For any other metric:
            X — feature matrix (n_train, n_features),
            y — label vector (n_train,).
        """
        y_arr = np.asarray(y)

        if self.metric == 'precomputed':
            X_arr = np.asarray(X, dtype=np.float64)
            if y_arr.ndim == 2:
                self.classes_ = np.arange(y_arr.shape[1])
                self.y_ohe_train_ = y_arr.astype(np.float64)
            else:
                self.classes_ = unique_labels(y_arr)
                self.y_ohe_train_ = _to_ohe(y_arr, self.classes_)
            self.K_train_ = X_arr
        else:
            X_arr = np.asarray(X, dtype=np.float64)
            if self.forest is None:
                raise ValueError(
                    "The `forest` parameter cannot be None when metric != 'precomputed'."
                )
            self.classes_ = unique_labels(y_arr)
            self.forest_ = clone(self.forest)
            self.forest_.fit(X_arr, y_arr)
            self.X_train_ = X_arr
            self.y_ohe_train_ = _to_ohe(y_arr, self.classes_)
            self.n_features_in_ = X_arr.shape[1]

        return self

    # ------------------------------------------------------------------

    def predict_proba(self, X):
        """
        Return probability matrix (n_test, n_classes).

        When metric='precomputed':
            X — kernel matrix (n_test, n_train).
        """
        check_is_fitted(self)
        X = np.asarray(X, dtype=np.float64)

        if self.metric == 'precomputed':
            K = X
        else:
            K = _compute_kernel(
                X_query=X,
                X_train=self.X_train_,
                forest=self.forest_,
                metric=self.metric,
                alpha=self.alpha,
                h=self.h,
                r=self.r,
                flat_metric=self.flat_metric,
            )

        # NW gives an estimate of the conditional expectation of OHE -> probabilities
        proba = _nadaraya_watson(K, self.y_ohe_train_)   # (n_test, n_classes)
        # Project onto simplex (in case of numerical errors)
        proba = np.clip(proba, 0.0, None)
        row_sums = proba.sum(axis=1, keepdims=True)
        proba = proba / np.where(row_sums == 0, 1.0, row_sums)
        return proba

    def predict(self, X):
        """Return predicted class labels."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


# ---------------------------------------------------------------------------
# Helper function: one-hot encoding
# ---------------------------------------------------------------------------

def _to_ohe(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Конвертирует вектор меток в OHE-матрицу."""
    n = len(y)
    k = len(classes)
    ohe = np.zeros((n, k), dtype=np.float64)
    for idx, cls in enumerate(classes):
        ohe[y == cls, idx] = 1.0
    return ohe


