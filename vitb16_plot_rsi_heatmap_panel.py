"""
Plot 2b: RSI Small Heatmaps — One Panel Per Augmentation Type
===============================================================
6 panels arranged in a 2×3 or 3×2 grid. Each panel is one augmentation type.
Within each panel:
  Rows    = extractors (ResNet50, ViT-B/16, DINOv2...)
  Columns = intensities for that specific augmentation

No padding, no gray cells — each panel has exactly the right number of columns.
Cell values are annotated with the mean RSI.

Usage:
    1. Update CSV_PATHS below.
    2. Run: python plot_rsi_small_heatmaps.py
    3. Output saved to results/figures/
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from pathlib import Path

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
CSV_PATHS_L2 = [
    ("ResNet50", Path("data/age_group_experiment_data/rsi_level2_norm_train.csv")),
    ("ViT-B/16", Path("data/age_group_experiment_data/results/rsi_level2_centroid_norm_train.csv")),
    # ("DINOv2",   Path(".../results/dinov2_rsi_level2_centroid_train.csv")),
]
'''
CSV_PATHS_L3 = [
    ("ResNet50", Path("C:/Users/mushfika_rahman1/Documents/RA Work Fall 24/resnet50_experiments/results/rsi_level3_centroid_train.csv")),
    ("ViT-B/16", Path("C:/Users/mushfika_rahman1/Documents/RA Work Fall 24/CVPR-workshop/vit-experiments/results/rsi_level3_centroid_train.csv")),
    # ("DINOv2",   Path(".../results/dinov2_rsi_level3_centroid_train.csv")),
]
'''
OUTPUT_DIR = Path("C:/Users/mushfika_rahman1/Documents/RA Work Fall 24/resnet50_experiments/results/figures")

# Augmentation types with their intensity labels for display
AUG_PANELS = [
    {"aug_type": "rotation",    "title": "Rotation",    "intensities": ["15", "45", "90", "180"],
     "col_labels": ["15°", "45°", "90°", "180°"]},
    {"aug_type": "brightness",  "title": "Brightness",  "intensities": ["0.2", "0.5", "0.8"],
     "col_labels": ["α=0.2", "α=0.5", "α=0.8"]},
    {"aug_type": "contrast",    "title": "Contrast",    "intensities": ["0.2", "0.5", "0.8"],
     "col_labels": ["α=0.2", "α=0.5", "α=0.8"]},
    {"aug_type": "blur",        "title": "Blur",        "intensities": ["0.5", "1.0", "2.0"],
     "col_labels": ["σ=0.5", "σ=1.0", "σ=2.0"]},
    {"aug_type": "random_crop", "title": "Random Crop", "intensities": ["0.9", "0.7", "0.5"],
     "col_labels": ["keep 90%", "keep 70%", "keep 50%"]},
    {"aug_type": "flip",        "title": "Flip",        "intensities": ["horizontal", "vertical"],
     "col_labels": ["Horizontal", "Vertical"]},
]

# ──────────────────────────────────────────────
# PLOTTING STYLE
# ──────────────────────────────────────────────
plt.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 10,
    "axes.titlesize"   : 11,
    "axes.labelsize"   : 10,
    "xtick.labelsize"  : 9,
    "ytick.labelsize"  : 10,
    "figure.dpi"       : 300,
    "savefig.dpi"      : 300,
    "savefig.bbox"     : "tight",
})

# ──────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────
def load_rsi_data(csv_paths):
    dfs = []
    for label, path in csv_paths:
        if not path.exists():
            print(f"[WARN] Missing: {path}, skipping {label}")
            continue
        df = pd.read_csv(path)
        df["extractor"] = label
        if "stable" in df.columns:
            df = df[df["stable"] == True].copy()
        dfs.append(df)
    if not dfs:
        raise RuntimeError("No CSV files found.")
    return pd.concat(dfs, ignore_index=True)

# ──────────────────────────────────────────────
# PLOT SMALL HEATMAPS
# ──────────────────────────────────────────────
def plot_small_heatmaps(df, rsi_col, level_label, output_path):
    """
    2×3 grid of small heatmaps. Each panel = one augmentation type.
    Rows within each panel = extractors.
    Columns within each panel = intensities (specific to that aug type).
    """
    n_panels = len(AUG_PANELS)
    n_rows, n_cols_grid = 2, 3   # 2×3 grid layout

    extractors = sorted(df["extractor"].unique(),
                        key=lambda x: ["ResNet50", "ViT-B/16", "DINOv2"].index(x)
                        if x in ["ResNet50", "ViT-B/16", "DINOv2"] else 99)
    n_ext = len(extractors)

    # Colormap: diverging, centered at RSI=1
    vmin, vmax = -0.6, 1.5
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    cmap = plt.cm.RdYlGn

    fig, axes = plt.subplots(n_rows, n_cols_grid,
                              figsize=(4.5 * n_cols_grid, 2.2 * n_rows + 0.8))
    axes_flat = axes.flatten()

    for panel_idx, panel_cfg in enumerate(AUG_PANELS):
        ax = axes_flat[panel_idx]

        aug_type     = panel_cfg["aug_type"]
        title        = panel_cfg["title"]
        intensities  = panel_cfg["intensities"]
        col_labels   = panel_cfg["col_labels"]
        n_int        = len(intensities)

        # Build matrix: (n_extractors × n_intensities)
        matrix = np.full((n_ext, n_int), np.nan)
        for i, ext in enumerate(extractors):
            for j, intensity in enumerate(intensities):
                sub = df[(df["aug_type"] == aug_type) &
                         (df["intensity"] == str(intensity)) &
                         (df["extractor"] == ext)]
                if not sub.empty:
                    matrix[i, j] = sub[rsi_col].mean()

        # Plot heatmap
        im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")

        # Annotate each cell with the RSI value
        for i in range(n_ext):
            for j in range(n_int):
                val = matrix[i, j]
                if np.isnan(val):
                    continue
                # Choose text color for readability
                text_color = "white" if val < 0.2 or val > 1.4 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=10, fontweight="bold", color=text_color)

        # Labels
        ax.set_xticks(range(n_int))
        ax.set_xticklabels(col_labels, fontsize=8)
        ax.set_yticks(range(n_ext))
        ax.set_yticklabels(extractors, fontsize=9)
        ax.set_title(title, fontweight="bold", fontsize=12, pad=8)

        # Add thin grid lines between cells
        for edge in range(n_int + 1):
            ax.axvline(edge - 0.5, color="white", linewidth=1.5)
        for edge in range(n_ext + 1):
            ax.axhline(edge - 0.5, color="white", linewidth=1.5)

    # Hide any unused panels (if n_panels < n_rows * n_cols_grid)
    for idx in range(n_panels, n_rows * n_cols_grid):
        axes_flat[idx].set_visible(False)

    # Shared colorbar
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(f"RSI ({level_label})", fontsize=10)
    # Add reference markers on colorbar
    cbar.ax.axhline(y=1.0, color="black", linewidth=1, linestyle="--")
    cbar.ax.text(1.3, 1.0, "RSI=1", va="center", ha="left",
                 fontsize=7, transform=cbar.ax.get_yaxis_transform())

    fig.suptitle(f"RSI by Augmentation Type {level_label}",
                 fontweight="bold", fontsize=12, y=1.04)

    fig.subplots_adjust(hspace=0.45, wspace=0.35)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {output_path}")

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[INFO] Plotting RSI small heatmaps ostracod age group")
    df_l2 = load_rsi_data(CSV_PATHS_L2)
    plot_small_heatmaps(df_l2, "RSI_L2_centroid", "ostracod-age-group",
                        OUTPUT_DIR / "rsi_small_heatmaps_L2_t.png")
    '''
    print("[INFO] Plotting RSI small heatmaps — Level 3")
    df_l3 = load_rsi_data(CSV_PATHS_L3)
    plot_small_heatmaps(df_l3, "RSI_L3_centroid", "Level 3",
                        OUTPUT_DIR / "rsi_small_heatmaps_L3.png")
    '''
    print("\n[DONE]")


if __name__ == "__main__":
    main()