# Group: C06 | Members: 100564529, 100564772, 100564578
"""Data analysis, cleaning, geometric normalisation, and feature engineering (Task 6)."""

import json
import math
from pathlib import Path

RAW_LANDMARK_COLS = [f"{axis}_{i}" for i in range(21) for axis in ("x", "y", "z")]

ENGINEERED_FEATURE_NAMES = (
    [f"norm_{axis}_{i}" for i in range(21) for axis in ("x", "y", "z")]
    + [f"dist_wrist_tip_{tip}" for tip in (4, 8, 12, 16, 20)]
    + [
        "curl_thumb_4_2",
        "curl_index_8_5",
        "curl_middle_12_9",
        "curl_ring_16_13",
        "curl_pinky_20_17",
        "gap_4_8",
        "gap_8_12",
        "gap_12_16",
        "gap_16_20",
        "thumb_to_mid_mcp_4_9",
    ]
)

DISTANCE_FEATURE_COLS = ENGINEERED_FEATURE_NAMES[63:]


def _euclid3d(p1, p2) -> float:
    """3D Euclidean distance between two (x, y, z) points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)


def extract_engineered_features(raw_63: list[float]) -> list[float]:
    """Transform raw 63 MediaPipe coords into position/scale-invariant 78-dim features.

    This exact row-independent function is shared between offline preprocessing
    (Task 6) and real-time inference (Task 8) to guarantee zero train/serving skew.
    """
    if len(raw_63) != 63:
        raise ValueError(f"Expected 63 raw coordinates, got {len(raw_63)}.")

    pts = [(raw_63[3 * i], raw_63[3 * i + 1], raw_63[3 * i + 2]) for i in range(21)]
    wx, wy, wz = pts[0]  # Wrist landmark (index 0)

    # 1. Translation invariance: shift wrist to (0, 0, 0)
    shifted = [(x - wx, y - wy, z - wz) for (x, y, z) in pts]

    # 2. Scale invariance: divide by maximum distance from wrist
    max_dist = max((_euclid3d(p, (0.0, 0.0, 0.0)) for p in shifted), default=0.0)
    scale = max_dist if max_dist > 1e-8 else 1.0
    norm_pts = [(x / scale, y / scale, z / scale) for (x, y, z) in shifted]

    features = [coord for pt in norm_pts for coord in pt]

    # 3. Engineered geometric distances (fingertip extension, curl, inter-finger gaps)
    for tip in (4, 8, 12, 16, 20):
        features.append(_euclid3d(norm_pts[0], norm_pts[tip]))

    for tip, base in ((4, 2), (8, 5), (12, 9), (16, 13), (20, 17)):
        features.append(_euclid3d(norm_pts[tip], norm_pts[base]))

    for a, b in ((4, 8), (8, 12), (12, 16), (16, 20), (4, 9)):
        features.append(_euclid3d(norm_pts[a], norm_pts[b]))

    return features


def _infer_student_ids(df, dataset_dir: str = "dataset") -> list[str]:
    """Match rows in cw_data.csv to student IDs from sorted dataset/<LETTER>/*.jpg."""
    ds_root = Path(dataset_dir)
    if not ds_root.exists():
        return ["unknown"] * len(df)

    records = []
    for letter_dir in sorted(ds_root.iterdir()):
        if not letter_dir.is_dir():
            continue
        label = letter_dir.name.strip().upper()
        if len(label) != 1 or not ("A" <= label <= "Z"):
            continue
        for img_file in sorted(letter_dir.iterdir()):
            if img_file.suffix.lower() in (".jpg", ".jpeg", ".png"):
                student_id = img_file.name.split("_")[0]
                records.append((student_id, label))

    if len(records) == len(df) and list(df["target"]) == [lbl for _, lbl in records]:
        return [sid for sid, _ in records]
    return ["unknown"] * len(df)


def filter_training_outliers(X_train_df, y_train_s, z_thresh: float = 4.0):
    """Filter extreme per-class geometric outliers strictly within a training split.

    Never call this on test or validation samples: per-class mean and std are
    estimated exclusively from (X_train_df, y_train_s) and only training rows are pruned.
    """
    import numpy as np
    import pandas as pd

    X_df = X_train_df.copy()
    y_s = pd.Series(y_train_s, index=X_df.index)
    keep_mask = pd.Series(True, index=X_df.index)

    for _, grp_idx in y_s.groupby(y_s).groups.items():
        if len(grp_idx) < 5:
            continue
        vals = X_df.loc[grp_idx, DISTANCE_FEATURE_COLS].to_numpy(dtype=float)
        mean = vals.mean(axis=0)
        std = np.where(vals.std(axis=0) > 1e-6, vals.std(axis=0), 1.0)
        max_z = np.abs((vals - mean) / std).max(axis=1)
        outlier_idx = grp_idx[max_z > z_thresh]
        keep_mask.loc[outlier_idx] = False

    n_removed = int((~keep_mask).sum())
    return X_df.loc[keep_mask].copy(), y_s.loc[keep_mask].copy(), n_removed


def run_preprocessing_pipeline(
    input_csv: str = "data/cw_data.csv",
    output_csv: str = "data/cw_data_processed.csv",
    output_dir: str = "outputs",
    meta_path: str = "models/preprocessing_meta.json",
    dataset_dir: str = "dataset",
):
    """Run row-local cleaning & feature engineering, then train-only EDA/outlier checks."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    out_plots = Path(output_dir)
    out_plots.mkdir(parents=True, exist_ok=True)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(meta_path).parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    df["student_id"] = _infer_student_ids(df, dataset_dir=dataset_dir)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns from {input_csv}.")

    # --- 1. Exploratory Data Analysis (Raw) ---
    zero_mask = df[RAW_LANDMARK_COLS].abs().sum(axis=1) == 0.0
    raw_counts = df["target"].value_counts().sort_index()
    print(f"Zero-vector noise rows (failed detections): {int(zero_mask.sum())}")
    print(
        f"Raw coordinate range: min={df[RAW_LANDMARK_COLS].min().min():.4f}, "
        f"max={df[RAW_LANDMARK_COLS].max().max():.4f}"
    )

    # --- 2. Row-Independent Cleaning & Feature Extraction (Zero Cross-Sample Leakage) ---
    df_clean = df.loc[~zero_mask].dropna(subset=RAW_LANDMARK_COLS + ["target"]).copy()
    before_dedup = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=RAW_LANDMARK_COLS).copy()
    print(f"Removed {before_dedup - len(df_clean)} exact duplicate rows.")

    engineered_rows = [
        extract_engineered_features(row)
        for row in df_clean[RAW_LANDMARK_COLS].to_numpy(dtype=float).tolist()
    ]
    feat_df = pd.DataFrame(engineered_rows, columns=ENGINEERED_FEATURE_NAMES, index=df_clean.index)
    feat_df["target"] = df_clean["target"].values
    feat_df["student_id"] = df_clean["student_id"].values

    # Save row-level transformed dataset (before any train/test split or outlier filtering)
    feat_df.to_csv(output_csv, index=False)
    classes = sorted(feat_df["target"].unique().tolist())
    meta = {
        "feature_names": ENGINEERED_FEATURE_NAMES,
        "classes": classes,
        "label_to_id": {c: i for i, c in enumerate(classes)},
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    # --- 3. Train-Only Outlier Inspection, PCA, and Feature Importance ---
    X_all = feat_df[ENGINEERED_FEATURE_NAMES]
    y_all = feat_df["target"]
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_all, y_all, test_size=0.2, stratify=y_all, random_state=42
    )
    X_train_clean, y_train_clean, n_train_outliers = filter_training_outliers(
        X_train_raw, y_train_raw, z_thresh=4.0
    )
    print(
        f"Train/Test split (80/20 stratified): train_raw={len(X_train_raw)}, "
        f"train_outliers_removed={n_train_outliers}, train_clean={len(X_train_clean)}, "
        f"test_untouched={len(X_test_raw)}"
    )

    # Class distribution plot: Raw vs Cleaned Train vs Untouched Test
    train_counts = y_train_clean.value_counts().sort_index()
    test_counts = y_test_raw.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    x_idx = np.arange(len(raw_counts))
    ax.bar(x_idx - 0.25, raw_counts.values, width=0.25, label="Raw Total", alpha=0.85)
    ax.bar(
        x_idx,
        [train_counts.get(lbl, 0) for lbl in raw_counts.index],
        width=0.25,
        label="Train (Outlier-Filtered)",
        alpha=0.85,
    )
    ax.bar(
        x_idx + 0.25,
        [test_counts.get(lbl, 0) for lbl in raw_counts.index],
        width=0.25,
        label="Test (Untouched)",
        alpha=0.85,
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(raw_counts.index)
    ax.set_xlabel("ASL Letter")
    ax.set_ylabel("Sample Count")
    ax.set_title("Class Distribution: Raw Total vs Train (Cleaned) vs Untouched Test")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_plots / "class_distribution.png", dpi=150)
    plt.close(fig)

    # PCA fitted strictly on cleaned training set
    pca = PCA(n_components=2, random_state=42)
    X_train_2d = pca.fit_transform(X_train_clean.to_numpy(dtype=float))
    y_train_np = y_train_clean.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 7))
    for cls in classes:
        mask = y_train_np == cls
        ax.scatter(X_train_2d[mask, 0], X_train_2d[mask, 1], label=cls, s=18, alpha=0.75)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("2D PCA of Normalised & Engineered ASL Features (Training Set Only)")
    ax.legend(ncol=4, fontsize=7, loc="best")
    plt.tight_layout()
    plt.savefig(out_plots / "pca_landmarks.png", dpi=150)
    plt.close(fig)

    # Feature importance fitted strictly on cleaned training set
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_clean.to_numpy(dtype=float), y_train_np)
    importances = rf.feature_importances_
    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([ENGINEERED_FEATURE_NAMES[i] for i in top_idx], importances[top_idx])
    ax.set_xlabel("Random Forest Feature Importance")
    ax.set_title("Top 15 Most Informative Hand Landmark Features (Training Set Only)")
    plt.tight_layout()
    plt.savefig(out_plots / "feature_importance.png", dpi=150)
    plt.close(fig)

    print(f"Saved leak-free transformed data to {output_csv} and train-only EDA plots to {out_plots}/.")
    return feat_df


if __name__ == "__main__":
    run_preprocessing_pipeline()
