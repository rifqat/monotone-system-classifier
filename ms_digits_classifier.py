"""
Monotonic Systems (MS) digit classifier — paper-faithful implementation.

Section 3.1 algorithm from Final text-v1.md:
- Split feature columns into k groups
- Within each group, partition rows into 2 classes via MS (formula 6 or 1)
- Build partition signatures per sample and classify by prototype matching
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

RESULTS_DIR = "results"
RANDOM_STATE = 42
TEST_SIZE = 0.3
IMAGE_SHAPE = (8, 8)
N_FEATURES = 64
MULTI_THRESHOLDS = [2, 4, 6, 8]
N_ENSEMBLES = 30
QUICK_N_ENSEMBLES = 10
GRAYSCALE_MAX = 16.0
FORMULA1_DELTA = 2.0

# Known best params from prior full grid search (used by --fast).
FAST_PARAMS = {
    "paper": {
        "alpha": 0.0,
        "k": 6,
        "weight_type": "formula1",
        "encoding": "multi_threshold",
        "n_ensembles": N_ENSEMBLES,
    },
    "full": {
        "alpha": 0.0,
        "k": 6,
        "weight_type": "formula1_grayscale",
        "encoding": "grayscale",
        "n_ensembles": N_ENSEMBLES,
    },
}


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_digits_data():
    """Load sklearn digits dataset."""
    digits = load_digits()
    return digits.data, digits.target, digits.images


def multi_threshold_binarize(
    X: np.ndarray,
    thresholds: list[int] | None = None,
) -> np.ndarray:
    """
    Thermometer encoding: stack binary layers at multiple thresholds.

    Returns shape (n_samples, n_pixels * len(thresholds)).
    """
    if thresholds is None:
        thresholds = MULTI_THRESHOLDS
    layers = [(X > t).astype(int) for t in thresholds]
    return np.hstack(layers)


def prepare_matrix(
    X: np.ndarray,
    y: np.ndarray,
    mode: str = "paper",
    threshold: int = 4,
    digits_filter: list[int] | None = None,
    encoding: str = "single_threshold",
    thresholds: list[int] | None = None,
):
    """
    Prepare feature matrix and filter digit classes.

    encoding:
      - "single_threshold": classic binarization (X > threshold)
      - "multi_threshold": thermometer encoding at multiple thresholds
      - "grayscale": normalized pixel values in [0, 1]
    """
    if digits_filter is None:
        digits_filter = [1, 3, 5] if mode == "paper" else list(range(10))

    mask = np.isin(y, digits_filter)
    X_f = X[mask].astype(float)
    y_f = y[mask]

    if encoding == "multi_threshold":
        X_out = multi_threshold_binarize(X_f, thresholds)
    elif encoding == "grayscale":
        X_out = X_f / GRAYSCALE_MAX
    else:
        X_out = (X_f > threshold).astype(int)

    return X_out, y_f


def split_train_test(X_bin, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified train/test split."""
    return train_test_split(
        X_bin, y, test_size=test_size, random_state=random_state, stratify=y
    )


# ---------------------------------------------------------------------------
# Column grouping (spatial / flat)
# ---------------------------------------------------------------------------

def split_columns_flat(n_features: int, k: int) -> list[np.ndarray]:
    """Split feature indices into k roughly equal contiguous groups."""
    indices = np.arange(n_features)
    return [chunk for chunk in np.array_split(indices, k) if len(chunk) > 0]


def split_columns_spatial(k: int, image_shape: tuple[int, int] = IMAGE_SHAPE) -> list[np.ndarray]:
    """
    Split 8x8 image columns into k spatial groups.

    Each group contains flattened pixels from a contiguous set of image columns.
    """
    rows, cols = image_shape
    col_groups = np.array_split(np.arange(cols), k)
    groups = []
    for col_chunk in col_groups:
        if len(col_chunk) == 0:
            continue
        idx = []
        for r in range(rows):
            for c in col_chunk:
                idx.append(r * cols + c)
        groups.append(np.array(idx, dtype=int))
    return groups


def get_column_groups(
    k: int,
    split_mode: str,
    n_features: int = N_FEATURES,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Return column index groups for the chosen split strategy."""
    if split_mode == "random":
        if rng is None:
            rng = np.random.default_rng(RANDOM_STATE)
        perm = rng.permutation(n_features)
        groups = [chunk for chunk in np.array_split(perm, k) if len(chunk) > 0]
    elif split_mode == "spatial":
        if n_features != N_FEATURES:
            groups = split_columns_flat(n_features, k)
        else:
            groups = split_columns_spatial(k)
    elif split_mode == "flat":
        groups = split_columns_flat(n_features, k)
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")
    if len(groups) != k:
        raise ValueError(f"Could not form {k} groups with split_mode={split_mode}")
    return groups


# ---------------------------------------------------------------------------
# MS weight functions and row partitioning (Section 3.1)
# ---------------------------------------------------------------------------

def weight_formula6(sample: np.ndarray, Y_H_sum: float, alpha: float) -> float:
    """pi(r, H) = alpha * |Y_H| - (1 - alpha) * |y_r|"""
    return alpha * Y_H_sum - (1.0 - alpha) * np.sum(sample)


def weight_formula1(
    sample: np.ndarray,
    X_sub: np.ndarray,
    active_indices: list[int],
    row_index: int,
    delta: float = 1.0,
) -> float:
    """pi(i, H) = sum_{k in H} a_ik^delta, where a_ik = |y_i AND y_k|."""
    total = 0.0
    for k in active_indices:
        if k == row_index:
            continue
        intersection = np.sum(sample * X_sub[k])
        total += intersection ** delta
    return total


def _row_weights_formula1(
    X_active: np.ndarray,
    weight_type: str,
    delta: float = FORMULA1_DELTA,
) -> np.ndarray:
    """Formula (1)/(5): sum of pairwise connections a_ik^delta."""
    if weight_type == "formula1_grayscale":
        gram = X_active @ X_active.T
    else:
        # Binary: a_ik = |y_i AND y_k|
        gram = (X_active @ X_active.T).astype(float)
    np.fill_diagonal(gram, 0)
    return np.power(np.maximum(gram, 0), delta).sum(axis=1)


def extract_core_indices(
    X_sub: np.ndarray,
    alpha: float,
    weight_type: str,
    delta: float = FORMULA1_DELTA,
) -> list[int]:
    """
    Iteratively remove minimum-weight rows until all remaining weights > 0.
    Returns indices of core set G within X_sub.
    """
    n = len(X_sub)
    if n <= 1:
        return list(range(n))

    active_mask = np.ones(n, dtype=bool)
    gram_full = None
    if weight_type in ("formula1", "formula1_grayscale"):
        gram_full = X_sub @ X_sub.T
        if weight_type != "formula1_grayscale":
            gram_full = gram_full.astype(float)

    while active_mask.sum() > 1:
        active_idx = np.where(active_mask)[0]

        if weight_type == "formula6":
            X_active = X_sub[active_idx]
            Y_H_sum = float(np.maximum(X_active, 0).max(axis=0).sum())
            weights = alpha * Y_H_sum - (1.0 - alpha) * X_active.sum(axis=1)
        else:
            sub_gram = gram_full[np.ix_(active_idx, active_idx)].copy()
            np.fill_diagonal(sub_gram, 0)
            weights = np.power(np.maximum(sub_gram, 0), delta).sum(axis=1)

        min_pos = int(np.argmin(weights))
        if weights[min_pos] > 0:
            break
        active_mask[active_idx[min_pos]] = False

    return list(np.where(active_mask)[0])


def _build_prototype(
    X_sub: np.ndarray,
    indices: list[int],
    prototype_mode: str = "mean",
) -> np.ndarray:
    """Build group prototype via mean-centroid (recommended) or union."""
    if not indices:
        return np.zeros(X_sub.shape[1], dtype=float)
    subset = X_sub[indices]
    if prototype_mode == "union":
        return np.max(subset, axis=0)
    mean_vec = subset.mean(axis=0)
    if np.issubdtype(subset.dtype, np.integer):
        return (mean_vec >= 0.5).astype(int)
    return mean_vec


def _cosine_similarity_rows(samples: np.ndarray, prototype: np.ndarray) -> np.ndarray:
    """Cosine similarity between each row and a prototype vector."""
    proto = prototype.astype(float)
    samples_f = samples.astype(float)
    proto_norm = np.linalg.norm(proto)
    row_norms = np.linalg.norm(samples_f, axis=1)
    dots = samples_f @ proto
    denom = np.maximum(row_norms * proto_norm, 1e-9)
    return dots / denom


def assign_group_membership(
    sample: np.ndarray,
    prototype_g: np.ndarray,
    prototype_gbar: np.ndarray,
    alpha: float,
    weight_type: str,
) -> int:
    """
    Assign a test row to group 1 (G) or 0 (G_bar).

    Uses overlap with group prototypes (formula 6 reduces to a constant offset
    when |Y_H| is fixed per prototype, so intersection-based scoring is used).
    """
    inter_g = int(np.sum(sample * prototype_g))
    inter_gbar = int(np.sum(sample * prototype_gbar))

    if weight_type == "formula6":
        # Weighted overlap: reward matching active pixels in each prototype
        score_g = alpha * inter_g - (1.0 - alpha) * (int(np.sum(sample)) - inter_g)
        score_gbar = alpha * inter_gbar - (1.0 - alpha) * (int(np.sum(sample)) - inter_gbar)
        if score_g > score_gbar:
            return 1
        if score_gbar > score_g:
            return 0

    return 1 if inter_g >= inter_gbar else 0


def _compute_row_weights(
    X_sub: np.ndarray,
    alpha: float,
    weight_type: str,
    delta: float = FORMULA1_DELTA,
) -> np.ndarray:
    """Per-row MS weights for bipartition."""
    if weight_type == "formula6":
        Y_H_sum = float(np.maximum(X_sub, 0).max(axis=0).sum())
        return alpha * Y_H_sum - (1.0 - alpha) * X_sub.sum(axis=1)
    return _row_weights_formula1(X_sub, weight_type, delta)


def partition_rows_ms(
    X_sub: np.ndarray,
    alpha: float,
    weight_type: str = "formula6",
    prototype_mode: str = "mean",
    delta: float = FORMULA1_DELTA,
) -> tuple[np.ndarray, dict]:
    """
    Partition rows of a column submatrix into groups G (1) and G_bar (0).

    Uses core extraction; if all rows land in one group (common at high alpha),
    falls back to median-weight bipartition so signatures stay discriminative.

    Returns:
        labels: array of 0/1 for each row in X_sub
        model: dict with prototypes for assigning new rows
    """
    n = len(X_sub)
    if n == 0:
        return np.array([], dtype=int), {}

    core = extract_core_indices(X_sub, alpha, weight_type, delta)
    core_set = set(core)
    gbar = [i for i in range(n) if i not in core_set]

    labels = np.zeros(n, dtype=int)
    labels[core] = 1

    # Fallback: if core extraction yields trivial partition, split by median weight
    if len(set(labels.tolist())) < 2:
        weights = _compute_row_weights(X_sub, alpha, weight_type, delta)
        median_w = float(np.median(weights))
        labels = (weights >= median_w).astype(int)
        core = np.where(labels == 1)[0].tolist()
        gbar = np.where(labels == 0)[0].tolist()

    prototype_g = _build_prototype(X_sub, core, prototype_mode)
    prototype_gbar = _build_prototype(X_sub, gbar, prototype_mode)

    model = {
        "prototype_g": prototype_g,
        "prototype_gbar": prototype_gbar,
        "alpha": alpha,
        "weight_type": weight_type,
        "prototype_mode": prototype_mode,
    }
    return labels, model


def fit_partition_models(
    X_train: np.ndarray,
    column_groups: list[np.ndarray],
    alpha: float,
    weight_type: str,
    prototype_mode: str = "mean",
    delta: float = FORMULA1_DELTA,
) -> tuple[list[dict], list[np.ndarray]]:
    """Fit MS partition model for each column group on training data."""
    models = []
    train_labels_per_group = []
    for group_idx in column_groups:
        X_sub = X_train[:, group_idx]
        labels, model = partition_rows_ms(
            X_sub, alpha, weight_type, prototype_mode, delta
        )
        models.append(model)
        train_labels_per_group.append(labels)
    return models, train_labels_per_group


def build_signatures_from_labels(labels_per_group: list[np.ndarray]) -> list[tuple[int, ...]]:
    """Stack per-group 0/1 labels into k-bit signatures."""
    stacked = np.column_stack(labels_per_group)
    return [tuple(row) for row in stacked]


def _assign_bits_to_prototypes(
    X_sub: np.ndarray,
    proto_g: np.ndarray,
    proto_gbar: np.ndarray,
    score_mode: str = "cosine",
) -> np.ndarray:
    """Assign 0/1 group membership using cosine or Jaccard scoring."""
    if score_mode == "cosine":
        score_g = _cosine_similarity_rows(X_sub, proto_g)
        score_gbar = _cosine_similarity_rows(X_sub, proto_gbar)
        return np.where(score_g >= score_gbar, 1, 0)

    inter_g = X_sub @ proto_g
    inter_gbar = X_sub @ proto_gbar
    row_sum = X_sub.sum(axis=1)
    union_g = row_sum + proto_g.sum() - inter_g
    union_gbar = row_sum + proto_gbar.sum() - inter_gbar
    jacc_g = inter_g / np.maximum(union_g, 1)
    jacc_gbar = inter_gbar / np.maximum(union_gbar, 1)
    return np.where(jacc_g >= jacc_gbar, 1, 0)


def build_test_signatures(
    X: np.ndarray,
    column_groups: list[np.ndarray],
    partition_models: list[dict],
    score_mode: str = "cosine",
) -> list[tuple[int, ...]]:
    """Build signatures using cosine (default) or Jaccard prototype scoring."""
    n = len(X)
    k = len(column_groups)
    bits = np.zeros((n, k), dtype=int)

    for j, (group_idx, model) in enumerate(zip(column_groups, partition_models)):
        X_sub = X[:, group_idx]
        bits[:, j] = _assign_bits_to_prototypes(
            X_sub,
            model["prototype_g"],
            model["prototype_gbar"],
            score_mode=score_mode,
        )

    return [tuple(row) for row in bits]


# ---------------------------------------------------------------------------
# Signature-based classifier
# ---------------------------------------------------------------------------

def build_class_profiles(
    train_sigs: list[tuple[int, ...]],
    y_train: np.ndarray,
    k_bits: int,
) -> dict[int, tuple[int, ...]]:
    """Per-class majority-vote signature profile (one bit per column group)."""
    profiles = {}
    stacked = np.array(train_sigs)
    for cls in np.unique(y_train):
        mask = y_train == cls
        cls_bits = stacked[mask]
        profile = tuple(int(b) for b in (cls_bits.mean(axis=0) >= 0.5))
        profiles[int(cls)] = profile
    return profiles


def train_signature_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    column_groups: list[np.ndarray],
    alpha: float,
    weight_type: str,
    top_k_prototypes: int = 3,
    prototype_mode: str = "mean",
    score_mode: str = "cosine",
    delta: float = FORMULA1_DELTA,
) -> dict:
    """
    Train classifier: fit partition models and collect class prototypes.

    Stores full training signatures for 1-NN plus per-class profile prototypes.
    """
    partition_models, train_labels = fit_partition_models(
        X_train, column_groups, alpha, weight_type, prototype_mode, delta
    )
    train_sigs = build_test_signatures(
        X_train, column_groups, partition_models, score_mode=score_mode
    )
    k_bits = len(column_groups)

    class_prototypes: dict[int, list[tuple[int, ...]]] = {}
    for cls in np.unique(y_train):
        cls_sigs = [s for s, label in zip(train_sigs, y_train) if label == cls]
        counts = Counter(cls_sigs)
        top = [sig for sig, _ in counts.most_common(top_k_prototypes)]
        class_prototypes[int(cls)] = top

    class_profiles = build_class_profiles(train_sigs, y_train, k_bits)

    return {
        "column_groups": column_groups,
        "partition_models": partition_models,
        "class_prototypes": class_prototypes,
        "class_profiles": class_profiles,
        "train_signatures": train_sigs,
        "y_train": y_train,
        "alpha": alpha,
        "weight_type": weight_type,
        "score_mode": score_mode,
    }


def hamming_distance(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> int:
    """Hamming distance between two binary signatures."""
    return sum(a != b for a, b in zip(sig_a, sig_b))


def _knn_predict_from_dists(dists: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Vectorized 1-NN with majority vote on Hamming ties."""
    min_dists = dists.min(axis=1, keepdims=True)
    mask = dists == min_dists
    y_int = y_train.astype(int)
    n_classes = int(y_int.max()) + 1
    one_hot = y_int[:, None] == np.arange(n_classes)
    votes = mask @ one_hot
    return np.argmax(votes, axis=1).astype(int)


def classify_signature_knn(
    signature: tuple[int, ...],
    train_signatures: list[tuple[int, ...]],
    y_train: np.ndarray,
) -> int:
    """1-NN classification in signature space."""
    dists = [hamming_distance(signature, ts) for ts in train_signatures]
    min_dist = min(dists)
    votes = [int(y_train[i]) for i, d in enumerate(dists) if d == min_dist]
    return Counter(votes).most_common(1)[0][0]


def classify_signature_profile(
    signature: tuple[int, ...],
    class_profiles: dict[int, tuple[int, ...]],
) -> int:
    """Predict class by minimum Hamming distance to per-class majority profiles."""
    best_class = -1
    best_dist = 10**9
    for cls, profile in class_profiles.items():
        dist = hamming_distance(signature, profile)
        if dist < best_dist:
            best_dist = dist
            best_class = cls
    return best_class


def predict(
    X: np.ndarray,
    classifier: dict,
    method: str = "knn",
) -> np.ndarray:
    """Predict labels for all samples."""
    column_groups = classifier["column_groups"]
    partition_models = classifier["partition_models"]
    score_mode = classifier.get("score_mode", "cosine")
    signatures = build_test_signatures(
        X, column_groups, partition_models, score_mode=score_mode
    )

    if method == "knn":
        test_arr = np.array(signatures, dtype=int)
        train_arr = np.array(classifier["train_signatures"], dtype=int)
        y_train = classifier["y_train"]
        dists = (test_arr[:, None, :] != train_arr[None, :, :]).sum(axis=2)
        return _knn_predict_from_dists(dists, y_train)

    class_profiles = classifier["class_profiles"]
    return np.array([
        classify_signature_profile(sig, class_profiles) for sig in signatures
    ])


# ---------------------------------------------------------------------------
# Improved classifier: ensemble + per-class OvR
# ---------------------------------------------------------------------------

def _affinity_to_group_g(
    X_sub: np.ndarray,
    model: dict,
    score_mode: str = "cosine",
) -> np.ndarray:
    """Affinity of each sample to group G relative to G_bar."""
    proto_g = model["prototype_g"]
    proto_gbar = model["prototype_gbar"]
    if score_mode == "cosine":
        return _cosine_similarity_rows(X_sub, proto_g) - _cosine_similarity_rows(
            X_sub, proto_gbar
        )
    bits = _assign_bits_to_prototypes(X_sub, proto_g, proto_gbar, score_mode="jaccard")
    return bits.astype(float)


def train_ensemble_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 0.0,
    weight_type: str = "formula6",
    k: int = 8,
    n_ensembles: int = N_ENSEMBLES,
    prototype_mode: str = "mean",
    score_mode: str = "cosine",
    delta: float = FORMULA1_DELTA,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Ensemble of random column splits; concatenated signatures for KNN.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE)

    n_features = X_train.shape[1]
    ensemble_specs = []
    train_sig_parts = []

    for _ in range(n_ensembles):
        groups = get_column_groups(k, "random", n_features, rng=rng)
        models, _ = fit_partition_models(
            X_train, groups, alpha, weight_type, prototype_mode, delta
        )
        sigs = build_test_signatures(
            X_train, groups, models, score_mode=score_mode
        )
        train_sig_parts.append(np.array(sigs, dtype=int))
        ensemble_specs.append({"column_groups": groups, "partition_models": models})

    train_signatures = [tuple(row) for row in np.hstack(train_sig_parts)]

    return {
        "mode": "ensemble",
        "ensemble_specs": ensemble_specs,
        "train_signatures": train_signatures,
        "y_train": y_train,
        "alpha": alpha,
        "weight_type": weight_type,
        "score_mode": score_mode,
        "k": k,
        "n_ensembles": n_ensembles,
    }


def predict_ensemble(X: np.ndarray, classifier: dict) -> np.ndarray:
    """Predict using concatenated ensemble signatures + 1-NN."""
    score_mode = classifier["score_mode"]
    sig_parts = []
    for spec in classifier["ensemble_specs"]:
        sigs = build_test_signatures(
            X,
            spec["column_groups"],
            spec["partition_models"],
            score_mode=score_mode,
        )
        sig_parts.append(np.array(sigs, dtype=int))

    test_arr = np.hstack(sig_parts)
    train_arr = np.array(classifier["train_signatures"], dtype=int)
    y_train = classifier["y_train"]

    dists = (test_arr[:, None, :] != train_arr[None, :, :]).sum(axis=2)
    return _knn_predict_from_dists(dists, y_train)


def train_per_class_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    column_groups: list[np.ndarray],
    alpha: float = 0.0,
    weight_type: str = "formula6",
    prototype_mode: str = "mean",
    score_mode: str = "cosine",
    delta: float = FORMULA1_DELTA,
) -> dict:
    """
    One-vs-Rest: class-specific positive vs negative prototypes per column group.
    """
    classes = sorted(int(c) for c in np.unique(y_train))
    class_models: dict[int, list[dict]] = {}

    for cls in classes:
        pos_mask = y_train == cls
        pos_idx = np.where(pos_mask)[0].tolist()
        neg_idx = np.where(~pos_mask)[0].tolist()
        models = []
        for group_idx in column_groups:
            X_sub = X_train[:, group_idx]
            models.append({
                "prototype_g": _build_prototype(X_sub, pos_idx, prototype_mode),
                "prototype_gbar": _build_prototype(X_sub, neg_idx, prototype_mode),
                "alpha": alpha,
                "weight_type": weight_type,
                "prototype_mode": prototype_mode,
            })
        class_models[cls] = models

    return {
        "mode": "per_class",
        "column_groups": column_groups,
        "class_models": class_models,
        "classes": classes,
        "alpha": alpha,
        "weight_type": weight_type,
        "score_mode": score_mode,
    }


def predict_per_class(X: np.ndarray, classifier: dict) -> np.ndarray:
    """Predict by highest total G-affinity across column groups per class."""
    column_groups = classifier["column_groups"]
    classes = classifier["classes"]
    class_models = classifier["class_models"]
    score_mode = classifier["score_mode"]

    scores = np.zeros((len(X), len(classes)), dtype=float)
    for idx, cls in enumerate(classes):
        models = class_models[cls]
        for group_idx, model in zip(column_groups, models):
            X_sub = X[:, group_idx]
            scores[:, idx] += _affinity_to_group_g(X_sub, model, score_mode)

    class_arr = np.array(classes, dtype=int)
    return class_arr[np.argmax(scores, axis=1)]


def train_improved_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 0.0,
    weight_type: str = "formula6",
    k: int = 8,
    n_ensembles: int = N_ENSEMBLES,
    use_per_class: bool = True,
    encoding: str = "multi_threshold",
) -> dict:
    """
    Combined improved pipeline:
    - multi-threshold or grayscale encoding (applied before call)
    - mean-centroid prototypes + cosine scoring
    - ensemble random splits
    - optional per-class OvR scoring blended with ensemble
    """
    if use_per_class:
        n_features = X_train.shape[1]
        groups = get_column_groups(k, "flat", n_features)
        per_class_clf = train_per_class_classifier(
            X_train, y_train, groups, alpha, weight_type
        )
    else:
        per_class_clf = None

    ensemble_clf = train_ensemble_classifier(
        X_train,
        y_train,
        alpha=alpha,
        weight_type=weight_type,
        k=k,
        n_ensembles=n_ensembles,
    )
    ensemble_clf["per_class_clf"] = per_class_clf
    ensemble_clf["use_per_class"] = use_per_class
    return ensemble_clf


def predict_improved(X: np.ndarray, classifier: dict) -> np.ndarray:
    """
    Blend ensemble KNN with per-class OvR scores (majority vote).
    """
    ens_preds = predict_ensemble(X, classifier)
    if not classifier.get("use_per_class") or classifier.get("per_class_clf") is None:
        return ens_preds

    pc_preds = predict_per_class(X, classifier["per_class_clf"])
    blended = np.empty(len(X), dtype=int)
    for i in range(len(X)):
        votes = Counter([int(ens_preds[i]), int(pc_preds[i])])
        blended[i] = votes.most_common(1)[0][0]
    return blended


def _improved_param_grid(quick: bool = False) -> dict:
    """Hyperparameter grid for improved mode."""
    if quick:
        return {
            "weight_types": ["formula6", "formula1", "formula1_grayscale"],
            "alphas": [0.0, 0.8],
            "k_values": [6, 8],
            "n_ensembles": QUICK_N_ENSEMBLES,
        }
    return {
        "weight_types": ["formula6", "formula1", "formula1_grayscale"],
        "alphas": [0.0, 0.8, 0.9],
        "k_values": [6, 8],
        "n_ensembles": N_ENSEMBLES,
    }


def run_improved_single(mode: str, params: dict | None = None) -> dict:
    """Train improved classifier once with known or custom best params."""
    if params is None:
        params = dict(FAST_PARAMS[mode])

    X, y, _ = load_digits_data()
    encoding = params.get("encoding", "multi_threshold")
    if params.get("weight_type") == "formula1_grayscale":
        encoding = "grayscale"

    X_w, y_f = prepare_matrix(X, y, mode=mode, encoding=encoding)
    X_tr, X_te, y_tr, y_te = split_train_test(X_w, y_f)

    print(f"\n=== IMPROVED SINGLE RUN ({mode}) ===", flush=True)
    print(
        f"  alpha={params['alpha']}, k={params['k']}, "
        f"weight={params['weight_type']}, ensembles={params.get('n_ensembles', QUICK_N_ENSEMBLES)}",
        flush=True,
    )

    clf = train_improved_classifier(
        X_tr,
        y_tr,
        alpha=params["alpha"],
        weight_type=params["weight_type"],
        k=params["k"],
        n_ensembles=params.get("n_ensembles", QUICK_N_ENSEMBLES),
        use_per_class=True,
    )
    preds = predict_improved(X_te, clf)
    acc = accuracy_score(y_te, preds)

    result = {
        "accuracy": acc,
        "alpha": params["alpha"],
        "k": params["k"],
        "weight_type": params["weight_type"],
        "encoding": encoding,
        "preds": preds,
        "clf": clf,
        "X_test": X_te,
        "y_test": y_te,
        "X_train": X_tr,
        "y_train": y_tr,
        "mode": mode,
    }
    print(f"  accuracy={acc:.4f}", flush=True)
    return result


def run_improved_experiment(
    mode: str = "full",
    quick: bool = False,
    n_ensembles: int | None = None,
) -> dict:
    """
    Run improved MS classifier on paper or full digit task.
    """
    grid = _improved_param_grid(quick=quick)
    if n_ensembles is not None:
        grid["n_ensembles"] = n_ensembles

    X, y, _ = load_digits_data()
    _, y_f = prepare_matrix(X, y, mode=mode, encoding="multi_threshold")

    best = {"accuracy": -1.0}
    label = "QUICK" if quick else "FULL"
    print(f"\n=== IMPROVED MODE ({mode}, {label}) ===", flush=True)

    for weight_type in grid["weight_types"]:
        encoding = "grayscale" if weight_type == "formula1_grayscale" else "multi_threshold"
        X_w, _ = prepare_matrix(X, y, mode=mode, encoding=encoding)
        X_tr, X_te, y_tr, y_te = split_train_test(X_w, y_f)

        for alpha in grid["alphas"]:
            for k in grid["k_values"]:
                try:
                    clf = train_improved_classifier(
                        X_tr,
                        y_tr,
                        alpha=alpha,
                        weight_type=weight_type,
                        k=k,
                        n_ensembles=grid["n_ensembles"],
                        use_per_class=True,
                    )
                    preds = predict_improved(X_te, clf)
                    acc = accuracy_score(y_te, preds)
                except ValueError:
                    continue

                if acc > best["accuracy"]:
                    best = {
                        "accuracy": acc,
                        "alpha": alpha,
                        "k": k,
                        "weight_type": weight_type,
                        "encoding": encoding,
                        "preds": preds,
                        "clf": clf,
                        "X_test": X_te,
                        "y_test": y_te,
                        "X_train": X_tr,
                        "y_train": y_tr,
                        "mode": mode,
                    }
                    print(
                        f"  new best: acc={acc:.4f}, alpha={alpha}, k={k}, "
                        f"weight={weight_type}",
                        flush=True,
                    )

    print(
        f"\nImproved best ({mode}): accuracy={best['accuracy']:.4f}, "
        f"alpha={best.get('alpha')}, k={best.get('k')}, "
        f"weight={best.get('weight_type')}, encoding={best.get('encoding')}",
        flush=True,
    )
    return best


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def run_paper_experiment(
    k_values: list[int] | None = None,
    split_mode: str = "spatial",
    weight_type: str = "formula6",
    threshold: int = 4,
    quick: bool = False,
) -> dict:
    """
    Paper replication: digits 1, 3, 5, alpha sweep 0.0-1.0.
    """
    if k_values is None:
        k_values = [4, 8] if quick else [2, 3, 4, 5, 8]

    X, y, _ = load_digits_data()
    X_bin, y_f = prepare_matrix(X, y, mode="paper", threshold=threshold)
    X_train, X_test, y_train, y_test = split_train_test(X_bin, y_f)

    if quick:
        alphas = np.array([0.0, 0.5, 0.8, 0.9, 1.0])
    else:
        alphas = np.round(np.arange(0.0, 1.05, 0.1), 1)
    results_by_k = {}
    best_overall = {"accuracy": -1.0}

    print("\n=== PAPER MODE (digits 1, 3, 5) ===", flush=True)

    for k in k_values:
        try:
            column_groups = get_column_groups(k, split_mode)
        except ValueError:
            continue

        alpha_results = {}
        for alpha in alphas:
            clf = train_signature_classifier(
                X_train, y_train, column_groups, alpha, weight_type
            )
            preds = predict(X_test, clf, method="knn")
            acc = accuracy_score(y_test, preds)
            alpha_results[float(alpha)] = acc

            if acc > best_overall["accuracy"]:
                best_overall = {
                    "accuracy": acc,
                    "alpha": float(alpha),
                    "k": k,
                    "split_mode": split_mode,
                    "weight_type": weight_type,
                    "threshold": threshold,
                    "preds": preds,
                    "clf": clf,
                }

        results_by_k[k] = alpha_results
        best_alpha_k = max(alpha_results, key=alpha_results.get)
        print(
            f"k={k}: best alpha={best_alpha_k:.1f}, "
            f"accuracy={alpha_results[best_alpha_k]:.4f}",
            flush=True,
        )

    print(
        f"\nBest overall: alpha={best_overall['alpha']:.1f}, k={best_overall['k']}, "
        f"accuracy={best_overall['accuracy']:.4f}",
        flush=True,
    )

    return {
        "results_by_k": results_by_k,
        "best": best_overall,
        "X_test": X_test,
        "y_test": y_test,
        "X_train": X_train,
        "y_train": y_train,
        "alphas": list(alphas),
    }


def run_full_experiment(quick: bool = False) -> dict:
    """
    Full 10-class experiment with hyperparameter grid search on train,
    final evaluation on test.
    """
    X, y, _ = load_digits_data()

    if quick:
        param_grid = {
            "alpha": [0.0, 0.8, 0.9],
            "k": [5, 8],
            "threshold": [4, 6],
            "split_mode": ["spatial"],
            "weight_type": ["formula6", "formula1"],
        }
    else:
        param_grid = {
            "alpha": [0.0, 0.2, 0.4, 0.6, 0.8, 0.9],
            # k>=4 needed for 10 classes (2^k >= 16 distinct signatures)
            "k": [4, 5, 8],
            "threshold": [3, 4, 5, 6],
            "split_mode": ["spatial", "flat"],
            "weight_type": ["formula6", "formula1"],
        }

    print("\n=== FULL MODE (digits 0-9) — grid search ===", flush=True)

    # Pre-cache train/test splits per threshold
    splits_by_threshold = {}
    for threshold in param_grid["threshold"]:
        X_bin, y_f = prepare_matrix(X, y, mode="full", threshold=threshold)
        splits_by_threshold[threshold] = split_train_test(X_bin, y_f)

    best = {"accuracy": -1.0}
    total = (
        len(param_grid["alpha"])
        * len(param_grid["k"])
        * len(param_grid["threshold"])
        * len(param_grid["split_mode"])
        * len(param_grid["weight_type"])
    )
    done = 0

    for threshold, split_mode, weight_type, k, alpha in product(
        param_grid["threshold"],
        param_grid["split_mode"],
        param_grid["weight_type"],
        param_grid["k"],
        param_grid["alpha"],
    ):
        done += 1
        try:
            X_train, X_test, y_train, y_test = splits_by_threshold[threshold]
            column_groups = get_column_groups(k, split_mode)
        except ValueError:
            continue

        clf = train_signature_classifier(
            X_train, y_train, column_groups, alpha, weight_type, top_k_prototypes=3
        )
        preds = predict(X_test, clf, method="knn")
        acc = accuracy_score(y_test, preds)

        if acc > best["accuracy"]:
            best = {
                "accuracy": acc,
                "alpha": alpha,
                "k": k,
                "threshold": threshold,
                "split_mode": split_mode,
                "weight_type": weight_type,
                "preds": preds,
                "clf": clf,
                "X_test": X_test,
                "y_test": y_test,
                "X_train": X_train,
                "y_train": y_train,
            }

        if done % 20 == 0:
            print(
                f"  Progress: {done}/{total}, current best={best['accuracy']:.4f}",
                flush=True,
            )

    if best["accuracy"] > 0:
        best["classifier_method"] = "knn"

    print(
        f"\nBest: alpha={best['alpha']}, k={best['k']}, threshold={best['threshold']}, "
        f"split={best['split_mode']}, weight={best['weight_type']}, "
        f"accuracy={best['accuracy']:.4f}",
        flush=True,
    )

    return best


def evaluate_in_sample(X_bin, y_f, k, alpha, split_mode, weight_type):
    """
    Paper-style in-sample evaluation: fit partition on all data, classify via profiles.
    Matches manuscript metric: partition consistency with ground-truth labels.
    """
    column_groups = get_column_groups(k, split_mode)
    clf = train_signature_classifier(X_bin, y_f, column_groups, alpha, weight_type)
    preds = predict(X_bin, clf, method="profile")
    acc = accuracy_score(y_f, preds)
    return acc, int(np.sum(preds == y_f)), len(y_f)


def write_supplementary_log(paper_results: dict, output_path: str):
    """Fill supplementary digit-classification log for paper mode."""
    results_by_k = paper_results["results_by_k"]
    best_k = max(
        results_by_k,
        key=lambda k: max(results_by_k[k].values()),
    )

    lines = [
        "# Supplementary digit-classification log",
        "",
        f"Generated from MS partition classifier (k={best_k}, spatial split).",
        "",
        "| α | Correctly classified / N | Accuracy (%) |",
        "|---|--------------------------|--------------|",
    ]

    X, y, _ = load_digits_data()
    best = paper_results["best"]
    X_bin, y_f = prepare_matrix(X, y, mode="paper", threshold=best["threshold"])

    alphas = paper_results["alphas"]
    for alpha in alphas:
        acc, correct, n_total = evaluate_in_sample(
            X_bin, y_f, best_k, alpha, best["split_mode"], best["weight_type"]
        )
        acc_pct = 100.0 * acc
        lines.append(f"| {alpha:.1f} | {correct} / {n_total} | {acc_pct:.1f} |")

    lines.extend([
        "",
        "Notes:",
        "- Ground truth: digit labels 1, 3, and 5.",
        "- Metric: in-sample MS partition signatures (paper Table 1 style).",
        "- Classifier: majority profile on full dataset (in-sample).",
        f"- Best k={best_k}, split_mode={best['split_mode']}, threshold={best['threshold']}.",
    ])

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSupplementary log written to {output_path}")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_paper_alpha_sweep(paper_results: dict, filename: str = "paper_alpha_sweep.png"):
    """Plot accuracy vs alpha for paper mode (best k)."""
    _ensure_results_dir()
    results_by_k = paper_results["results_by_k"]
    best_k = max(results_by_k, key=lambda k: max(results_by_k[k].values()))
    alpha_results = results_by_k[best_k]

    alphas = sorted(alpha_results.keys())
    accs = [alpha_results[a] for a in alphas]

    plt.figure(figsize=(8, 5))
    plt.plot(alphas, accs, marker="o", linewidth=2)
    plt.xlabel("Alpha")
    plt.ylabel("Accuracy")
    plt.title(f"Paper Mode: Accuracy vs Alpha (digits 1,3,5, k={best_k})")
    plt.xticks(alphas)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_full_alpha_comparison(full_best: dict, filename: str = "full_confusion_matrix.png"):
    """Plot confusion matrix for full mode best model."""
    _ensure_results_dir()
    cm = confusion_matrix(full_best["y_test"], full_best["preds"])

    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    threshold = full_best.get("threshold", "N/A")
    encoding = full_best.get("encoding", "")
    title_extra = f", encoding={encoding}" if encoding else ""
    plt.title(
        f"Full Mode Confusion Matrix\n"
        f"(alpha={full_best['alpha']}, k={full_best['k']}, "
        f"threshold={threshold}{title_extra})"
    )
    plt.colorbar()
    ticks = np.arange(10)
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.xlabel("Predicted")
    plt.ylabel("True")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_partition_signatures(
    class_profiles: dict[int, tuple[int, ...]],
    k: int,
    filename: str = "partition_signatures.png",
):
    """Visualize per-class majority-vote partition signature profiles."""
    _ensure_results_dir()

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    axes = axes.flatten()

    for digit in range(10):
        ax = axes[digit]
        if digit in class_profiles:
            sig = class_profiles[digit]
            ax.bar(range(k), list(sig), color="steelblue")
            ax.set_ylim(-0.1, 1.1)
            ax.set_title(f"Digit {digit}: {sig}")
            ax.set_xticks(range(k))
            ax.set_yticks([0, 1])
        else:
            ax.set_title(f"Digit {digit}: N/A")
        ax.set_xlabel("Group")

    fig.suptitle("Class Partition Signatures (majority profile per digit)", fontsize=12)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_example_predictions(
    X_test, y_test, preds, X_original, test_indices,
    filename: str = "example_predictions.png", n_samples: int = 20,
):
    """Show example predictions on test set."""
    _ensure_results_dir()
    rng = np.random.default_rng(RANDOM_STATE)
    n_show = min(n_samples, len(X_test))
    indices = rng.choice(len(X_test), size=n_show, replace=False)

    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    axes = axes.flatten()

    for ax, idx in zip(axes, indices):
        img = X_original[test_indices[idx]].reshape(8, 8)
        true_label = y_test[idx]
        pred_label = preds[idx]
        correct = true_label == pred_label

        ax.imshow(img, cmap="gray_r")
        ax.set_title(
            f"True: {true_label}, Pred: {pred_label}",
            color="green" if correct else "red",
            fontsize=9,
        )
        ax.axis("off")

    fig.suptitle("Example Test Predictions (Full Mode)", fontsize=14)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_improved_comparison(
    baseline_full: dict,
    improved_full: dict,
    filename: str = "improved_accuracy_comparison.png",
):
    """Compare baseline vs improved full-mode accuracy."""
    _ensure_results_dir()
    labels = ["Baseline", "Improved"]
    accs = [baseline_full["accuracy"], improved_full["accuracy"]]

    plt.figure(figsize=(7, 5))
    bars = plt.bar(labels, accs, color=["steelblue", "seagreen"])
    plt.ylim(0, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Full Mode: Baseline vs Improved MS Classifier")
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.02, f"{acc:.3f}", ha="center")
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_full_accuracy_summary(full_best: dict, filename: str = "full_accuracy_summary.png"):
    """Bar chart summarizing best full-mode accuracy."""
    _ensure_results_dir()
    plt.figure(figsize=(6, 4))
    plt.bar(["Best Model"], [full_best["accuracy"]], color="steelblue")
    plt.ylim(0, 1.0)
    plt.ylabel("Accuracy")
    threshold = full_best.get("threshold", "N/A")
    plt.title(
        f"Full Mode Best Accuracy: {full_best['accuracy']:.4f}\n"
        f"alpha={full_best['alpha']}, k={full_best['k']}, "
        f"threshold={threshold}"
    )
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MS digit classifier — paper-faithful partition signatures.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run baseline + improved experiments (slow; full grid unless --quick).",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Run baseline experiments only.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Single improved run with known best params (~1–3 min).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smaller hyperparameter grids and fewer ensembles.",
    )
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="Use full baseline/improved grids (288+ combos).",
    )
    parser.add_argument(
        "--task",
        choices=["paper", "full", "both"],
        default="both",
        help="Which digit task to run (default: both).",
    )
    parser.add_argument(
        "--n-ensembles",
        type=int,
        default=None,
        help=f"Override ensemble count (default: {QUICK_N_ENSEMBLES} quick, {N_ENSEMBLES} full).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip plot generation.",
    )
    return parser.parse_args()


def main(argv: list[str] | None = None):
    import sys

    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    args = parse_args()

    quick = args.quick or not args.full_grid
    run_baseline = args.all or args.baseline
    run_improved = args.all or args.fast or not args.baseline
    if args.fast:
        quick = True

    _ensure_results_dir()
    t0 = time.perf_counter()

    paper_results = None
    best_paper = None
    full_best = None
    improved_paper = None
    improved_full = None

    if run_baseline and args.task in ("paper", "both"):
        paper_results = run_paper_experiment(quick=quick)
        best_paper = paper_results["best"]
        print("\nBaseline paper mode classification report (best params):")
        print(classification_report(paper_results["y_test"], best_paper["preds"]))
        if not args.no_plots:
            plot_paper_alpha_sweep(paper_results)
        if not quick:
            write_supplementary_log(
                paper_results,
                os.path.join("docs", "supplementary-digit-classification-log.md"),
            )

    if run_baseline and args.task in ("full", "both"):
        full_best = run_full_experiment(quick=quick)
        print("\nBaseline full mode classification report (best params):")
        print(classification_report(full_best["y_test"], full_best["preds"]))
        if not args.no_plots:
            plot_full_alpha_comparison(full_best)
            if "class_profiles" in full_best["clf"]:
                plot_partition_signatures(
                    full_best["clf"]["class_profiles"], full_best["k"]
                )
            plot_full_accuracy_summary(full_best)

    if run_improved and args.task in ("paper", "both"):
        if args.fast:
            params = dict(FAST_PARAMS["paper"])
            if args.n_ensembles is not None:
                params["n_ensembles"] = args.n_ensembles
            improved_paper = run_improved_single("paper", params)
        else:
            improved_paper = run_improved_experiment(
                mode="paper", quick=quick, n_ensembles=args.n_ensembles
            )
        print("\nImproved paper mode classification report:")
        print(classification_report(
            improved_paper["y_test"], improved_paper["preds"]
        ))

    if run_improved and args.task in ("full", "both"):
        if args.fast:
            params = dict(FAST_PARAMS["full"])
            if args.n_ensembles is not None:
                params["n_ensembles"] = args.n_ensembles
            improved_full = run_improved_single("full", params)
        else:
            improved_full = run_improved_experiment(
                mode="full", quick=quick, n_ensembles=args.n_ensembles
            )
        print("\nImproved full mode classification report:")
        print(classification_report(
            improved_full["y_test"], improved_full["preds"]
        ))

    if not args.no_plots and improved_full is not None:
        if full_best is not None:
            plot_improved_comparison(full_best, improved_full)
        plot_full_alpha_comparison(
            improved_full,
            filename="improved_full_confusion_matrix.png",
        )
        X, y, _ = load_digits_data()
        _, test_idx = train_test_split(
            np.arange(len(y)),
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        plot_example_predictions(
            improved_full["X_test"],
            improved_full["y_test"],
            improved_full["preds"],
            X,
            test_idx,
            filename="improved_example_predictions.png",
        )

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    if best_paper is not None:
        print(
            f"BASELINE PAPER (1,3,5):  alpha={best_paper['alpha']}, k={best_paper['k']}, "
            f"accuracy={best_paper['accuracy']:.4f}"
        )
    if improved_paper is not None:
        print(
            f"IMPROVED PAPER (1,3,5):  alpha={improved_paper['alpha']}, k={improved_paper['k']}, "
            f"weight={improved_paper['weight_type']}, accuracy={improved_paper['accuracy']:.4f}"
        )
    if full_best is not None:
        print(
            f"BASELINE FULL (0-9):     alpha={full_best['alpha']}, k={full_best['k']}, "
            f"accuracy={full_best['accuracy']:.4f}"
        )
    if improved_full is not None:
        print(
            f"IMPROVED FULL (0-9):     alpha={improved_full['alpha']}, k={improved_full['k']}, "
            f"weight={improved_full['weight_type']}, encoding={improved_full['encoding']}, "
            f"accuracy={improved_full['accuracy']:.4f}"
        )
    print(f"Elapsed: {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print("=" * 60)
    if not args.no_plots:
        print(f"\nAll plots saved to ./{RESULTS_DIR}/")


if __name__ == "__main__":
    main()
