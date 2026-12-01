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


def _euclid3d(p1, p2) -> float:
    """3D Euclidean distance between two (x, y, z) points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)


def extract_engineered_features(raw_63: list[float]) -> list[float]:
    """Transform raw 63 MediaPipe coords into position/scale-invariant 78-dim features.

    This exact function is shared between offline preprocessing (Task 6) and
    real-time inference (Task 8) to guarantee zero train/serving skew.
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


def run_preprocessing_pipeline(
    input_csv: str = "data/cw_data.csv",
    output_csv: str = "data/cw_data_processed.csv",
    output_dir: str = "outputs",
    meta_path: str = "models/preprocessing_meta.json",
):
    """Run EDA, cleaning, normalisation, feature engineering, and save visualisations."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier

    out_plots = Path(output_dir)
    out_plots.mkdir(parents=True, exist_ok=True)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(meta_path).parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns from {input_csv}.")

    # --- 1. Exploratory Data Analysis ---
    zero_mask = (df[RAW_LANDMARK_COLS].abs().sum(axis=1) == 0.0)
    raw_counts = df["target"].value_counts().sort_index()
    print(f"Zero-vector noise rows (failed detections): {int(zero_mask.sum())}")
    print(
        f"Raw coordinate range: min={df[RAW_LANDMARK_COLS].min().min():.4f}, "
        f"max={df[RAW_LANDMARK_COLS].max().max():.4f}"
    )

    # --- 2. Data Cleaning ---
    # Remove failed MediaPipe detections (all-zero rows) and missing values
    df_clean = df.loc[~zero_mask].dropna(subset=RAW_LANDMARK_COLS + ["target"]).copy()
    before_dedup = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=RAW_LANDMARK_COLS).copy()
    print(f"Removed {before_dedup - len(df_clean)} duplicate rows.")

    # Apply position + scale normalisation and engineered features
    engineered_rows = [
        extract_engineered_features(row)
        for row in df_clean[RAW_LANDMARK_COLS].to_numpy(dtype=float).tolist()
    ]
    feat_df = pd.DataFrame(engineered_rows, columns=ENGINEERED_FEATURE_NAMES, index=df_clean.index)
    feat_df["target"] = df_clean["target"].values

    # Remove per-class extreme geometric outliers (z-score > 4.0 across engineered distances)
    dist_cols = ENGINEERED_FEATURE_NAMES[63:]
    for _, grp in feat_df.groupby("target"):
        if len(grp) < 5:
            continue
        vals = grp[dist_cols].to_numpy()
        mean = vals.mean(axis=0)
        std = np.where(vals.std(axis=0) > 1e-6, vals.std(axis=0), 1.0)
        max_z = np.abs((vals - mean) / std).max(axis=1)
        outlier_idx = grp.index[max_z > 4.0]
        feat_df.loc[outlier_idx, "_outlier"] = True
    if "_outlier" in feat_df.columns:
        n_outliers = int(feat_df["_outlier"].fillna(False).sum())
        feat_df = feat_df[feat_df["_outlier"].isna()].drop(columns=["_outlier"]).copy()
    else:
        n_outliers = 0
    print(f"Removed {n_outliers} per-class geometric outliers. Final clean samples: {len(feat_df)}")

    # Save processed dataset & metadata
    feat_df.to_csv(output_csv, index=False)
    classes = sorted(feat_df["target"].unique().tolist())
    meta = {
        "feature_names": ENGINEERED_FEATURE_NAMES,
        "classes": classes,
        "label_to_id": {c: i for i, c in enumerate(classes)},
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    # --- 3. Visualisations for Report / Inspection ---
    clean_counts = feat_df["target"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    x_idx = np.arange(len(raw_counts))
    ax.bar(x_idx - 0.2, raw_counts.values, width=0.4, label="Raw", alpha=0.8)
    ax.bar(
        x_idx + 0.2,
        [clean_counts.get(lbl, 0) for lbl in raw_counts.index],
        width=0.4,
        label="Cleaned",
        alpha=0.8,
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(raw_counts.index)
    ax.set_xlabel("ASL Letter")
    ax.set_ylabel("Sample Count")
    ax.set_title("Class Distribution: Raw vs Cleaned Dataset")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_plots / "class_distribution.png", dpi=150)
    plt.close(fig)

    # PCA 2D projection
    X_vals = feat_df[ENGINEERED_FEATURE_NAMES].to_numpy()
    y_vals = feat_df["target"].to_numpy()
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_vals)
    fig, ax = plt.subplots(figsize=(9, 7))
    for cls in classes:
        mask = y_vals == cls
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], label=cls, s=18, alpha=0.75)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("2D PCA of Normalised & Engineered ASL Hand Features")
    ax.legend(ncol=4, fontsize=7, loc="best")
    plt.tight_layout()
    plt.savefig(out_plots / "pca_landmarks.png", dpi=150)
    plt.close(fig)

    # Feature importance ranking
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_vals, y_vals)
    importances = rf.feature_importances_
    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([ENGINEERED_FEATURE_NAMES[i] for i in top_idx], importances[top_idx])
    ax.set_xlabel("Random Forest Feature Importance")
    ax.set_title("Top 15 Most Informative Hand Landmark Features")
    plt.tight_layout()
    plt.savefig(out_plots / "feature_importance.png", dpi=150)
    plt.close(fig)

    print(f"Saved processed data to {output_csv} and EDA/FE plots to {out_plots}/.")
    return feat_df


if __name__ == "__main__":
    run_preprocessing_pipeline()
