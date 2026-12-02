# Group: C06 | Members: 100564529, 100564772, 100564578
"""Train, tune (5-fold CV), evaluate, compare, and save ASL classifiers (Task 7)."""

import json
from pathlib import Path
import pickle

from data_preprocessing import ENGINEERED_FEATURE_NAMES, filter_training_outliers
from knn import KNNClassifier, compute_classification_metrics

# Pre-specified model selection criterion using training 5-fold CV ONLY
# (Test set is reserved strictly for unbiased final reporting).
SELECTION_METRIC = "best_cv_acc"
SELECTION_TIEBREAKER = "best_cv_f1"


def _evaluate_model(model, X, y, classes):
    """Evaluate a fitted classifier using the unified metric suite."""
    preds = model.predict(X)
    probs = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    return compute_classification_metrics(y, preds, probs, classes=classes)


def _cross_val_score_5fold(make_model_fn, X_train_df, y_train_s, classes, n_splits: int = 5):
    """Run 5-fold stratified CV with fold-isolated outlier filtering (zero leakage)."""
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs = []
    f1s = []
    for tr_idx, va_idx in skf.split(X_train_df, y_train_s):
        X_tr_raw = X_train_df.iloc[tr_idx]
        y_tr_raw = y_train_s.iloc[tr_idx]
        # Estimate outlier stats ONLY from this fold's training rows
        X_tr_clean, y_tr_clean, _ = filter_training_outliers(X_tr_raw, y_tr_raw, z_thresh=4.0)

        model = make_model_fn()
        model.fit(X_tr_clean.to_numpy(dtype=float), y_tr_clean.to_numpy())

        # Validation fold is NEVER filtered by outlier stats or validation labels
        m = _evaluate_model(
            model,
            X_train_df.iloc[va_idx].to_numpy(dtype=float),
            y_train_s.iloc[va_idx].to_numpy(),
            classes,
        )
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])
    return sum(accs) / len(accs), sum(f1s) / len(f1s)


def _classifier_configs():
    """Return classifier factories, default baselines, and hyperparameter grids."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    return {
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
            "default": {"criterion": "gini", "max_depth": None, "min_samples_split": 2},
            "grid": {
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 8, 12, 16, 20],
                "min_samples_split": [2, 5, 10],
            },
        },
        "Random Forest": {
            "factory": lambda **kw: RandomForestClassifier(random_state=42, **kw),
            "default": {"n_estimators": 100, "max_depth": None, "min_samples_split": 2},
            "grid": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
            },
        },
        "SVM (RBF/Linear)": {
            "factory": lambda **kw: SVC(probability=True, random_state=42, **kw),
            "default": {"C": 1.0, "kernel": "rbf", "gamma": "scale"},
            "grid": {
                "C": [0.5, 1.0, 5.0, 10.0],
                "kernel": ["linear", "rbf"],
                "gamma": ["scale", "auto"],
            },
        },
    }


def _evaluate_loso(df, best_params_by_clf: dict, classes: list, out_path: Path):
    """Evaluate Leave-One-Student-Out cross-subject generalisation separately."""
    import matplotlib.pyplot as plt
    import numpy as np

    if "student_id" not in df.columns:
        return []
    students = sorted(s for s in df["student_id"].astype(str).unique() if s != "unknown")
    if len(students) < 2:
        return []

    configs = _classifier_configs()
    loso_records = []
    print("\n=== Leave-One-Student-Out (Cross-Subject Generalisation) ===")

    for name, spec in configs.items():
        params = best_params_by_clf[name]
        fold_accs = []
        fold_f1s = []
        per_student = {}

        for held_out in students:
            tr_mask = df["student_id"].astype(str) != held_out
            te_mask = ~tr_mask

            X_tr_raw = df.loc[tr_mask, ENGINEERED_FEATURE_NAMES]
            y_tr_raw = df.loc[tr_mask, "target"]
            X_tr_clean, y_tr_clean, _ = filter_training_outliers(X_tr_raw, y_tr_raw, z_thresh=4.0)

            X_te = df.loc[te_mask, ENGINEERED_FEATURE_NAMES].to_numpy(dtype=float)
            y_te = df.loc[te_mask, "target"].to_numpy()

            model = spec["factory"](**params)
            model.fit(X_tr_clean.to_numpy(dtype=float), y_tr_clean.to_numpy())
            m = _evaluate_model(model, X_te, y_te, classes)
            fold_accs.append(m["accuracy"])
            fold_f1s.append(m["macro_f1"])
            per_student[held_out] = round(m["accuracy"], 4)

        mean_acc = sum(fold_accs) / len(fold_accs)
        mean_f1 = sum(fold_f1s) / len(fold_f1s)
        print(f"{name:20s} | mean LOSO acc={mean_acc:.4f}, macro_f1={mean_f1:.4f} | per_student={per_student}")
        loso_records.append({
            "classifier": name,
            "mean_loso_acc": mean_acc,
            "mean_loso_macro_f1": mean_f1,
            "per_student_acc": per_student,
        })

    with open(out_path / "loso_results.json", "w", encoding="utf-8") as fh:
        json.dump(loso_records, fh, indent=2)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(loso_records))
    ax.bar(x, [r["mean_loso_acc"] for r in loso_records], width=0.5, color="#4C72B0")
    ax.set_xticks(x)
    ax.set_xticklabels([r["classifier"] for r in loso_records], rotation=12)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean LOSO Accuracy")
    ax.set_title("Leave-One-Student-Out Cross-Subject Generalisation")
    for idx, r in enumerate(loso_records):
        ax.text(idx, r["mean_loso_acc"] + 0.02, f"{r['mean_loso_acc']*100:.1f}%", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path / "loso_comparison.png", dpi=150)
    plt.close(fig)
    return loso_records


def main(
    processed_csv: str = "data/cw_data_processed.csv",
    model_out: str = "models/best_classifier.pkl",
    output_dir: str = "outputs",
):
    """Run leak-free split-first training, 5-fold CV tuning, evaluation, LOSO, and plots."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import ParameterGrid, train_test_split

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_csv)
    X_df = df[ENGINEERED_FEATURE_NAMES]
    y_s = df["target"]
    classes = sorted(y_s.unique().tolist())

    # 1. Split FIRST (80/20 stratified across photos); test set remains untouched
    X_train_df, X_test_df, y_train_s, y_test_s = train_test_split(
        X_df, y_s, test_size=0.2, stratify=y_s, random_state=42
    )
    X_test_np = X_test_df.to_numpy(dtype=float)
    y_test_np = y_test_s.to_numpy()
    print(
        f"Dataset split FIRST (stratified across photos): "
        f"train={len(X_train_df)}, test={len(X_test_df)} (untouched), classes={len(classes)}"
    )
    print(f"Pre-specified deployment selection criterion: {SELECTION_METRIC} (tie-breaker: {SELECTION_TIEBREAKER})")

    configs = _classifier_configs()
    summary_records = []
    tuning_mappings = {}
    tuning_table_rows = []
    best_params_by_clf = {}

    best_cv_selection_key = (-1.0, -1.0)
    best_overall_name = None
    best_overall_model = None
    best_overall_test_metrics = None

    # Train-only outlier filtering for final full-training-set refit
    X_train_clean_df, y_train_clean_s, n_train_outliers = filter_training_outliers(
        X_train_df, y_train_s, z_thresh=4.0
    )
    X_train_clean_np = X_train_clean_df.to_numpy(dtype=float)
    y_train_clean_np = y_train_clean_s.to_numpy()
    print(f"Train-set outlier filter removed {n_train_outliers} training rows (0 test rows removed).")

    for name, spec in configs.items():
        print(f"\n=== {name} ===")
        base_acc, base_f1 = _cross_val_score_5fold(
            lambda s=spec: s["factory"](**s["default"]), X_train_df, y_train_s, classes
        )
        print(f"Default 5-fold CV ({spec['default']}) -> accuracy={base_acc:.4f}, macro_f1={base_f1:.4f}")

        best_key = (-1.0, -1.0)
        best_params = None
        grid_results = []
        for idx, params in enumerate(ParameterGrid(spec["grid"])):
            cv_acc, cv_f1 = _cross_val_score_5fold(
                lambda s=spec, p=params: s["factory"](**p), X_train_df, y_train_s, classes
            )
            entry = {"config_index": idx, "params": params, "cv_acc": cv_acc, "cv_f1": cv_f1}
            grid_results.append(entry)
            tuning_table_rows.append({
                "classifier": name,
                "config_index": idx,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_acc": cv_acc,
                "cv_f1": cv_f1,
            })
            if (cv_acc, cv_f1) > best_key:
                best_key = (cv_acc, cv_f1)
                best_params = params

        best_cv_acc, best_cv_f1 = best_key
        best_params_by_clf[name] = best_params
        tuning_mappings[name] = grid_results
        print(f"Best CV params: {best_params} -> CV accuracy={best_cv_acc:.4f}, macro_f1={best_cv_f1:.4f}")

        # Retrain on cleaned full training set with best configuration and save model
        model = spec["factory"](**best_params)
        model.fit(X_train_clean_np, y_train_clean_np)
        train_metrics = _evaluate_model(model, X_train_clean_np, y_train_clean_np, classes)
        test_metrics = _evaluate_model(model, X_test_np, y_test_np, classes)

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        with open(Path(model_out).parent / f"{safe_name}.pkl", "wb") as fh:
            pickle.dump(model, fh)

        print(
            f"Retrained Train acc={train_metrics['accuracy']:.4f} | "
            f"Untouched Test acc={test_metrics['accuracy']:.4f}, "
            f"sens={test_metrics['macro_sensitivity']:.4f}, "
            f"f1={test_metrics['macro_f1']:.4f}, "
            f"auc={test_metrics['roc_auc_ovr']:.4f}"
        )

        summary_records.append({
            "classifier": name,
            "default_params": spec["default"],
            "default_cv_acc": base_acc,
            "default_cv_f1": base_f1,
            "best_cv_acc": best_cv_acc,
            "best_cv_f1": best_cv_f1,
            "best_params": best_params,
            "train_acc": train_metrics["accuracy"],
            "test_acc": test_metrics["accuracy"],
            "test_macro_sensitivity": test_metrics["macro_sensitivity"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_roc_auc_ovr": test_metrics["roc_auc_ovr"],
        })

        # Plot grid search results with readable index-to-params mapping note
        fig, ax = plt.subplots(figsize=(9, 4.5))
        indices = [r["config_index"] for r in grid_results]
        accs = [r["cv_acc"] for r in grid_results]
        ax.plot(indices, accs, marker="o")
        best_idx = max(grid_results, key=lambda r: (r["cv_acc"], r["cv_f1"]))["config_index"]
        ax.scatter([best_idx], [best_cv_acc], color="red", zorder=5, s=70, label=f"Best #{best_idx}: {best_params}")
        ax.axhline(base_acc, linestyle="--", color="gray", label=f"Default CV ({base_acc:.3f})")
        ax.set_xticks(indices)
        ax.set_xlabel("Hyperparameter Configuration Index (see outputs/cv_tuning_mappings.json & cv_tuning_table.csv)")
        ax.set_ylabel("5-Fold CV Accuracy")
        ax.set_title(f"{name} Hyperparameter Tuning (5-Fold CV, Fold-Isolated Outliers)")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_path / f"cv_tuning_{safe_name}.png", dpi=150)
        plt.close(fig)

        # Deployment model selected STRICTLY by Training 5-fold CV score (never test score)
        if best_key > best_cv_selection_key:
            best_cv_selection_key = best_key
            best_overall_name = name
            best_overall_model = model
            best_overall_test_metrics = test_metrics

    # Save best CV-selected classifier for Task 8 and tuning records
    with open(model_out, "wb") as fh:
        pickle.dump(best_overall_model, fh)
    with open(out_path / "model_comparison.json", "w", encoding="utf-8") as fh:
        json.dump(summary_records, fh, indent=2)
    with open(out_path / "cv_tuning_mappings.json", "w", encoding="utf-8") as fh:
        json.dump(tuning_mappings, fh, indent=2)
    pd.DataFrame(tuning_table_rows).to_csv(out_path / "cv_tuning_table.csv", index=False)

    print(
        f"\nSelected deployment model (by Training 5-fold CV {SELECTION_METRIC}): "
        f"{best_overall_name} (CV Acc={best_cv_selection_key[0]:.4f}, "
        f"Reported Test Acc={best_overall_test_metrics['accuracy']:.4f}) -> {model_out}"
    )

    # Plot classifier comparison bar chart
    comp_df = pd.DataFrame(summary_records)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comp_df))
    w = 0.25
    ax.bar(x - w, comp_df["default_cv_acc"], width=w, label="Default 5-Fold CV")
    ax.bar(x, comp_df["best_cv_acc"], width=w, label="Tuned 5-Fold CV")
    ax.bar(x + w, comp_df["test_acc"], width=w, label="Held-Out Test Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["classifier"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Classifier Performance Comparison (Split-First, Zero Leakage)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot confusion matrix for CV-selected deployment classifier on held-out test set
    best_preds = best_overall_model.predict(X_test_np)
    cm = confusion_matrix(y_test_np, best_preds, labels=classes)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted ASL Letter")
    ax.set_ylabel("True ASL Letter")
    ax.set_title(f"Held-Out Test Confusion Matrix — {best_overall_name} (Selected by 5-Fold CV)")
    plt.tight_layout()
    plt.savefig(out_path / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)

    # Separately evaluate and report Leave-One-Student-Out cross-subject generalisation
    _evaluate_loso(df, best_params_by_clf, classes, out_path)


if __name__ == "__main__":
    main()
