# Group: C06 | Members: 100564529, 100564772, 100564578
"""Train, tune (5-fold CV), evaluate, compare, and save ASL classifiers (Task 7)."""

import json
from pathlib import Path
import pickle

from knn import KNNClassifier, compute_classification_metrics


def _evaluate_model(model, X, y, classes):
    """Evaluate a fitted classifier using the unified metric suite."""
    preds = model.predict(X)
    probs = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    return compute_classification_metrics(y, preds, probs, classes=classes)


def _cross_val_score_5fold(make_model_fn, X_train, y_train, classes, n_splits: int = 5):
    """Run 5-fold stratified cross-validation returning mean accuracy and macro-F1."""
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs = []
    f1s = []
    for tr_idx, va_idx in skf.split(X_train, y_train):
        model = make_model_fn()
        model.fit(X_train[tr_idx], y_train[tr_idx])
        m = _evaluate_model(model, X_train[va_idx], y_train[va_idx], classes)
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])
    return sum(accs) / len(accs), sum(f1s) / len(f1s)


def main(
    processed_csv: str = "data/cw_data_processed.csv",
    model_out: str = "models/best_classifier.pkl",
    output_dir: str = "outputs",
):
    """Run stratified train/test split, 5-fold CV tuning, retraining, evaluation, and plots."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import ParameterGrid, train_test_split
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_csv)
    feature_cols = [c for c in df.columns if c != "target"]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["target"].to_numpy()
    classes = sorted(np.unique(y).tolist())

    # Stratified 80/20 split ensures all 26 ASL letters keep balanced proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Dataset split: train={len(X_train)}, test={len(X_test)}, classes={len(classes)}")

    configs = {
        "kNN (from scratch)": {
            "factory": lambda **kw: KNNClassifier(**kw),
            "default": {"k": 5, "metric": "euclidean", "weights": "uniform"},
            "grid": {
                "k": [1, 3, 5, 7, 9],
                "metric": ["euclidean", "manhattan"],
                "weights": ["uniform", "distance"],
            },
        },
        "Decision Tree": {
            "factory": lambda **kw: DecisionTreeClassifier(random_state=42, **kw),
            "default": {},
            "grid": {
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 8, 12, 16, 20],
                "min_samples_split": [2, 5, 10],
            },
        },
        "Random Forest": {
            "factory": lambda **kw: RandomForestClassifier(random_state=42, **kw),
            "default": {},
            "grid": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
            },
        },
        "SVM (RBF/Linear)": {
            "factory": lambda **kw: SVC(probability=True, random_state=42, **kw),
            "default": {},
            "grid": {
                "C": [0.5, 1.0, 5.0, 10.0],
                "kernel": ["linear", "rbf"],
                "gamma": ["scale", "auto"],
            },
        },
    }

    summary_records = []
    best_overall_name = None
    best_overall_model = None
    best_overall_test_acc = -1.0

    for name, spec in configs.items():
        print(f"\n=== {name} ===")
        base_acc, base_f1 = _cross_val_score_5fold(
            lambda s=spec: s["factory"](**s["default"]), X_train, y_train, classes
        )
        print(f"Default 5-fold CV -> accuracy={base_acc:.4f}, macro_f1={base_f1:.4f}")

        best_cv_acc = -1.0
        best_params = None
        grid_results = []
        for params in ParameterGrid(spec["grid"]):
            cv_acc, cv_f1 = _cross_val_score_5fold(
                lambda s=spec, p=params: s["factory"](**p), X_train, y_train, classes
            )
            grid_results.append({**params, "cv_acc": cv_acc, "cv_f1": cv_f1})
            if cv_acc > best_cv_acc:
                best_cv_acc = cv_acc
                best_params = params

        print(f"Best CV params: {best_params} -> CV accuracy={best_cv_acc:.4f}")

        # Retrain on entire training set with best configuration and save model
        model = spec["factory"](**best_params)
        model.fit(X_train, y_train)
        train_metrics = _evaluate_model(model, X_train, y_train, classes)
        test_metrics = _evaluate_model(model, X_test, y_test, classes)

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        with open(Path(model_out).parent / f"{safe_name}.pkl", "wb") as fh:
            pickle.dump(model, fh)

        print(
            f"Retrained Train acc={train_metrics['accuracy']:.4f} | "
            f"Test acc={test_metrics['accuracy']:.4f}, "
            f"sens={test_metrics['macro_sensitivity']:.4f}, "
            f"auc={test_metrics['roc_auc_ovr']:.4f}"
        )

        summary_records.append({
            "classifier": name,
            "default_cv_acc": base_acc,
            "best_cv_acc": best_cv_acc,
            "best_params": best_params,
            "train_acc": train_metrics["accuracy"],
            "test_acc": test_metrics["accuracy"],
            "test_macro_sensitivity": test_metrics["macro_sensitivity"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_roc_auc_ovr": test_metrics["roc_auc_ovr"],
        })

        # Plot grid search results across configurations
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(range(len(grid_results)), [r["cv_acc"] for r in grid_results], marker="o")
        ax.axhline(base_acc, linestyle="--", color="gray", label=f"Default CV ({base_acc:.3f})")
        ax.set_xlabel("Hyperparameter Configuration Index")
        ax.set_ylabel("5-Fold CV Accuracy")
        ax.set_title(f"{name} Hyperparameter Tuning (5-Fold CV)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(out_path / f"cv_tuning_{safe_name}.png", dpi=150)
        plt.close(fig)

        if test_metrics["accuracy"] > best_overall_test_acc:
            best_overall_test_acc = test_metrics["accuracy"]
            best_overall_name = name
            best_overall_model = model

    # Save best overall classifier for Task 8
    with open(model_out, "wb") as fh:
        pickle.dump(best_overall_model, fh)
    with open(out_path / "model_comparison.json", "w", encoding="utf-8") as fh:
        json.dump(summary_records, fh, indent=2)

    print(f"\nBest overall classifier: {best_overall_name} (Test Acc={best_overall_test_acc:.4f}) -> {model_out}")

    # Plot classifier comparison bar chart
    comp_df = pd.DataFrame(summary_records)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comp_df))
    w = 0.25
    ax.bar(x - w, comp_df["default_cv_acc"], width=w, label="Default 5-Fold CV")
    ax.bar(x, comp_df["best_cv_acc"], width=w, label="Tuned 5-Fold CV")
    ax.bar(x + w, comp_df["test_acc"], width=w, label="Test Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["classifier"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Classifier Performance Comparison (Baseline vs Tuned CV vs Test)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot confusion matrix for best overall classifier on test set
    best_preds = best_overall_model.predict(X_test)
    cm = confusion_matrix(y_test, best_preds, labels=classes)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted ASL Letter")
    ax.set_ylabel("True ASL Letter")
    ax.set_title(f"Test Confusion Matrix — {best_overall_name}")
    plt.tight_layout()
    plt.savefig(out_path / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
