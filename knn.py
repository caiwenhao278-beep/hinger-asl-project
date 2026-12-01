# Group: C06 | Members: 100564529, 100564772, 100564578
"""k-Nearest Neighbours classifier implemented from scratch (Task 7).

STRICT CONSTRAINT: Only Python 3.12 standard built-in libraries are permitted.
No third-party libraries (numpy, pandas, scikit-learn, etc.) may be imported.
"""

from collections import Counter
import math
import random


def _to_float_matrix(X):
    """Convert list/array/DataFrame-like input into a list of float lists."""
    if hasattr(X, "to_numpy"):
        raw_rows = X.to_numpy().tolist()
    elif hasattr(X, "tolist"):
        raw_rows = X.tolist()
    else:
        raw_rows = X
    return [[float(val) for val in row] for row in raw_rows]


def _to_label_list(y):
    """Convert list/Series/array-like target vector into a Python list."""
    if hasattr(y, "tolist"):
        return list(y.tolist())
    return list(y)


class KNNClassifier:
    """From-scratch k-NN classifier using Python 3.12 standard library only."""

    def __init__(self, k: int = 5, metric: str = "euclidean", weights: str = "uniform"):
        """Initialise k-NN hyperparameters (k, metric, weights)."""
        if k < 1:
            raise ValueError("k must be at least 1.")
        if metric not in ("euclidean", "manhattan", "cosine"):
            raise ValueError("metric must be 'euclidean', 'manhattan', or 'cosine'.")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'.")
        self.k = int(k)
        self.metric = metric
        self.weights = weights
        self._X_train = []
        self._y_train = []
        self.classes_ = []

    def get_params(self, deep: bool = True):
        """Return estimator parameters (compatible with scikit-learn conventions)."""
        return {"k": self.k, "metric": self.metric, "weights": self.weights}

    def set_params(self, **params):
        """Update estimator parameters and return self."""
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter {key!r} for KNNClassifier.")
            setattr(self, key, value)
        return self

    def fit(self, X, y):
        """Store training feature vectors and class labels."""
        X_rows = _to_float_matrix(X)
        y_list = _to_label_list(y)
        if len(X_rows) != len(y_list):
            raise ValueError("X and y must have the same number of samples.")
        if not X_rows:
            raise ValueError("Training set cannot be empty.")

        self._X_train = X_rows
        self._y_train = y_list
        self.classes_ = sorted(set(y_list))
        return self

    def _distance(self, a: list[float], b: list[float]) -> float:
        """Compute distance between two equal-length feature vectors."""
        if self.metric == "euclidean":
            return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
        if self.metric == "manhattan":
            return sum(abs(x - y) for x, y in zip(a, b))
        # Cosine distance
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 1.0
        cos_sim = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
        return 1.0 - cos_sim

    def _k_nearest(self, sample: list[float]):
        """Return k nearest (distance, label) pairs for a single sample."""
        dists = [
            (self._distance(sample, train_vec), label)
            for train_vec, label in zip(self._X_train, self._y_train)
        ]
        dists.sort(key=lambda pair: pair[0])
        return dists[: min(self.k, len(dists))]

    def predict_proba(self, X) -> list[list[float]]:
        """Estimate class probability vectors aligned with self.classes_."""
        if not self._X_train:
            raise RuntimeError("KNNClassifier must be fitted before predicting.")

        X_rows = _to_float_matrix(X)
        class_to_idx = {cls: i for i, cls in enumerate(self.classes_)}
        num_classes = len(self.classes_)
        probabilities = []

        for sample in X_rows:
            neighbours = self._k_nearest(sample)
            weights_by_class = [0.0] * num_classes

            if self.weights == "uniform":
                for _, label in neighbours:
                    weights_by_class[class_to_idx[label]] += 1.0
            else:
                # Exact match receives dominant weight
                exact = [label for dist, label in neighbours if dist == 0.0]
                if exact:
                    for label in exact:
                        weights_by_class[class_to_idx[label]] += 1.0
                else:
                    for dist, label in neighbours:
                        weights_by_class[class_to_idx[label]] += 1.0 / (dist + 1e-9)

            total = sum(weights_by_class)
            if total == 0.0:
                probabilities.append([1.0 / num_classes] * num_classes)
            else:
                probabilities.append([w / total for w in weights_by_class])

        return probabilities

    def predict(self, X) -> list:
        """Predict class labels for feature vectors X."""
        probs = self.predict_proba(X)
        predictions = []
        for prob_row in probs:
            best_idx = max(range(len(self.classes_)), key=lambda idx: prob_row[idx])
            predictions.append(self.classes_[best_idx])
        return predictions


def _binary_roc_auc(y_true_bin: list[int], y_score: list[float]) -> float | None:
    """Compute exact binary ROC AUC using trapezoidal rule (handling score ties)."""
    positives = sum(y_true_bin)
    negatives = len(y_true_bin) - positives
    if positives == 0 or negatives == 0:
        return None

    paired = sorted(zip(y_score, y_true_bin), key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auc = 0.0

    i = 0
    n = len(paired)
    while i < n:
        score = paired[i][0]
        while i < n and paired[i][0] == score:
            if paired[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        tpr = tp / positives
        fpr = fp / negatives
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) * 0.5
        prev_tpr = tpr
        prev_fpr = fpr

    return auc


def compute_classification_metrics(y_true, y_pred, y_proba=None, classes=None) -> dict:
    """Compute Accuracy, Macro Sensitivity (Recall), Macro F1, and Macro OvR ROC AUC."""
    y_true_list = _to_label_list(y_true)
    y_pred_list = _to_label_list(y_pred)
    n = len(y_true_list)
    if n == 0 or n != len(y_pred_list):
        raise ValueError("y_true and y_pred must be non-empty and of equal length.")

    if classes is None:
        classes = sorted(set(y_true_list) | set(y_pred_list))

    accuracy = sum(1 for yt, yp in zip(y_true_list, y_pred_list) if yt == yp) / n

    recalls = []
    f1s = []
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true_list, y_pred_list) if yt == cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true_list, y_pred_list) if yt == cls and yp != cls)
        fp = sum(1 for yt, yp in zip(y_true_list, y_pred_list) if yt != cls and yp == cls)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        recalls.append(recall)
        f1s.append(f1)

    macro_sensitivity = sum(recalls) / len(recalls)
    macro_f1 = sum(f1s) / len(f1s)

    roc_auc_ovr = None
    if y_proba is not None:
        proba_rows = _to_float_matrix(y_proba)
        aucs = []
        for idx, cls in enumerate(classes):
            y_bin = [1 if yt == cls else 0 for yt in y_true_list]
            scores = [row[idx] for row in proba_rows]
            cls_auc = _binary_roc_auc(y_bin, scores)
            if cls_auc is not None:
                aucs.append(cls_auc)
        if aucs:
            roc_auc_ovr = sum(aucs) / len(aucs)

    return {
        "accuracy": accuracy,
        "macro_sensitivity": macro_sensitivity,
        "macro_f1": macro_f1,
        "roc_auc_ovr": roc_auc_ovr,
    }


def tester():
    """Validate pure-stdlib KNNClassifier on synthetic multi-class clusters."""
    rng = random.Random(42)
    X_train, y_train = [], []
    X_test, y_test = [], []
    centers = {"A": (0.0, 0.0), "B": (5.0, 0.0), "C": (0.0, 5.0)}

    for label, (cx, cy) in centers.items():
        for _ in range(20):
            X_train.append([cx + rng.uniform(-0.8, 0.8), cy + rng.uniform(-0.8, 0.8)])
            y_train.append(label)
        for _ in range(8):
            X_test.append([cx + rng.uniform(-0.8, 0.8), cy + rng.uniform(-0.8, 0.8)])
            y_test.append(label)

    clf = KNNClassifier(k=3, metric="euclidean", weights="distance")
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)
    metrics = compute_classification_metrics(y_test, preds, probs, classes=clf.classes_)

    print("Pure-stdlib KNNClassifier test metrics:", metrics)
    assert metrics["accuracy"] >= 0.95
    assert metrics["roc_auc_ovr"] >= 0.99
    print("All knn.py tests passed!")


if __name__ == "__main__":
    tester()
