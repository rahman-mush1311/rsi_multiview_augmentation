"""
Plot 4: t-SNE / UMAP Embedding Scatter Plots
===============================================
Visualizes the embedding space by projecting high-dimensional embeddings
(768-d or 2048-d) into 2D using t-SNE or UMAP.

Generates two types of plots:

  A) Colored by CLASS (day-old, 2W, 3W, 4W, non-ostracod)
     Shows class separability. Well-separated clusters = good features.
     One panel per extractor, side by side.

  B) Colored by OBJECT ID (subset of ~15 objects)
     Shows identity preservation. Tight object clusters = good invariance.
     Each view of the same object should cluster together.
     One panel per extractor, side by side.

Usage:
    1. Update CONFIG paths below.
    2. Run: python plot_embedding_scatter.py
    3. Output saved to results/figures/

Requires: pip install umap-learn scikit-learn matplotlib
"""

import json
import warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from sklearn.manifold import TSNE

# Try UMAP, fall back to t-SNE only if not available
try:
    import umap.umap_ as umap_module
    HAS_UMAP = True
except (ImportError, Exception):
    HAS_UMAP = False
    warnings.warn("UMAP not available. Using t-SNE instead.")

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
# Each entry: (label, embeddings_root, metadata_path)
EXTRACTORS = [
    ("ResNet50",
     Path("data/age_group_experiment_data/resnet50"),
     Path("data/age_group_experiment_data/metadata.json")),
    ("ViT-B/16",
     Path("data/age_group_experiment_data/vit_b16"),
     Path("data/age_group_experiment_data/vit_b16_metadata.json")),
    # ("DINOv2",
    #  Path(".../embeddings/dinov2_b14"),
    #  Path(".../embeddings/dinov2_b14_metadata.json")),
]

OUTPUT_DIR = Path("data/age_group_experiment_data/figures")

# Which split to visualize
VIS_SPLIT = "train"

# How many objects to show in the object-level identity plot
N_OBJECTS_TO_SHOW = 15

# Projection method: "umap" or "tsne"
PROJECTION = "umap" if HAS_UMAP else "tsne"

# Class colors
CLASS_COLORS = {
    "day-old"       : "#E53935",   # red
    "2W"            : "#FB8C00",   # orange
    "3W"            : "#43A047",   # green
    "4W"            : "#1E88E5",   # blue
    "NO"            : "#8E24AA",   # purple
}
CLASS_DISPLAY = {
    "day-old"       : "Day-old",
    "2W"            : "2 Week",
    "3W"            : "3 Week",
    "4W"            : "4 Week",
    "NO"            : "Non-ostracod",
}

# Random seed for reproducibility
SEED = 42

# ──────────────────────────────────────────────
# PLOTTING STYLE
# ──────────────────────────────────────────────
plt.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 10,
    "axes.titlesize"   : 12,
    "axes.labelsize"   : 10,
    "xtick.labelsize"  : 8,
    "ytick.labelsize"  : 8,
    "legend.fontsize"  : 8,
    "figure.dpi"       : 300,
    "savefig.dpi"      : 300,
    "savefig.bbox"     : "tight",
})

# ──────────────────────────────────────────────
# LOAD ALL VIEW EMBEDDINGS
# ──────────────────────────────────────────────
def load_all_views(embeddings_root, metadata_path, split):
    """
    Load all view embeddings for all objects in a given split.
    Returns:
      embeddings: (N_total_views, d) array
      labels:     list of subcategory per view
      object_ids: list of object_id per view
    """
    with open(metadata_path) as f:
        metadata = json.load(f)

    all_embeddings = []
    all_labels = []
    all_object_ids = []

    records = [r for r in metadata if r["split"] == split]

    for rec in records:
        npy_path = (
            embeddings_root
            / rec["split"]
            / rec["category"]
            / rec["subcategory"]
            / f"{rec['object_id']}.npy"
        )
        if not npy_path.exists():
            continue

        embs = np.load(npy_path)   # (N_views, d)
        for i in range(embs.shape[0]):
            all_embeddings.append(embs[i])
            all_labels.append(rec["subcategory"])
            all_object_ids.append(rec["object_id"])

    embeddings = np.array(all_embeddings)
    print(f"  Loaded {embeddings.shape[0]} views from {len(set(all_object_ids))} objects "
          f"(dim={embeddings.shape[1]})")

    return embeddings, all_labels, all_object_ids

# ──────────────────────────────────────────────
# PROJECTION
# ──────────────────────────────────────────────
def project_embeddings(embeddings, method="umap"):
    """Project high-dimensional embeddings to 2D."""
    print(f"  Projecting with {method.upper()}...")
    if method == "umap" and HAS_UMAP:
        reducer = umap_module.UMAP(n_components=2, random_state=SEED,
                            n_neighbors=15, min_dist=0.1, metric="cosine")
        coords = reducer.fit_transform(embeddings)
    else:
        reducer = TSNE(n_components=2, random_state=SEED,
                       perplexity=min(30, len(embeddings) - 1),
                       metric="cosine", init="pca")
        coords = reducer.fit_transform(embeddings)
    return coords

# ──────────────────────────────────────────────
# PLOT A: CLASS-LEVEL SCATTER
# ──────────────────────────────────────────────
def plot_class_scatter(all_data, output_path):
    """
    Side-by-side scatter plots colored by class.
    all_data: list of (extractor_name, coords_2d, labels)
    """
    n = len(all_data)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, (ext_name, coords, labels) in zip(axes, all_data):
        # Plot each class
        for subcat in CLASS_COLORS:
            mask = [l == subcat for l in labels]
            if not any(mask):
                continue
            idx = np.where(mask)[0]
            ax.scatter(coords[idx, 0], coords[idx, 1],
                      c=CLASS_COLORS[subcat],
                      label=CLASS_DISPLAY.get(subcat, subcat),
                      s=8, alpha=0.5, edgecolors="none")

        ax.set_title(ext_name, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{PROJECTION.upper()} dim 1")
        if ax == axes[0]:
            ax.set_ylabel(f"{PROJECTION.upper()} dim 2")

    # Shared legend
    handles, labels_legend = axes[0].get_legend_handles_labels()
    '''
    fig.legend(handles, labels_legend, loc="upper center",
               ncol=len(CLASS_COLORS), frameon=True,
               bbox_to_anchor=(0.5, 1.06), markerscale=2)
    '''
    fig.legend(handles, labels_legend, loc="upper center",
               ncol=len(CLASS_COLORS), frameon=True,
               bbox_to_anchor=(0.5, 1.02), markerscale=1.5,
               fontsize=7, handletextpad=0.3, columnspacing=0.8)

    #fig.suptitle(f"Embedding Space — Colored by Class ({VIS_SPLIT} split)",
                 #fontweight="bold", y=1.10)

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[SAVED] {output_path}")

# ──────────────────────────────────────────────
# PLOT B: OBJECT-LEVEL IDENTITY SCATTER
# ──────────────────────────────────────────────
def plot_object_scatter(all_data, all_object_ids_list, output_path):
    """
    Side-by-side scatter plots colored by object ID for a subset of objects.
    Shows whether views of the same object cluster together.
    """
    # Select a diverse subset of objects from the first extractor
    _, _, obj_ids_first = all_data[0][0], all_data[0][1], all_object_ids_list[0]

    # Pick N_OBJECTS_TO_SHOW objects with the most views, spread across classes
    from collections import Counter
    obj_counts = Counter(obj_ids_first)
    # Get objects sorted by view count
    sorted_objs = sorted(obj_counts.keys(), key=lambda x: obj_counts[x], reverse=True)

    # Get label for each object
    obj_to_label = {}
    for oid, lab in zip(all_object_ids_list[0], [d[2] for d in all_data][0]):
        obj_to_label[oid] = lab

    # Select objects: try to get some from each class
    selected = []
    per_class = {}
    for oid in sorted_objs:
        lab = obj_to_label.get(oid, "unknown")
        if lab not in per_class:
            per_class[lab] = 0
        if per_class[lab] < 3 and len(selected) < N_OBJECTS_TO_SHOW:
            selected.append(oid)
            per_class[lab] += 1
    # Fill remaining
    for oid in sorted_objs:
        if oid not in selected and len(selected) < N_OBJECTS_TO_SHOW:
            selected.append(oid)

    selected_set = set(selected)

    # Generate distinct colors for selected objects
    cmap = plt.cm.get_cmap("tab20", len(selected))
    obj_colors = {oid: cmap(i) for i, oid in enumerate(selected)}

    n = len(all_data)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, (ext_name, coords, labels), obj_ids in zip(axes, all_data, all_object_ids_list):
        # Plot non-selected objects in light gray
        non_mask = [oid not in selected_set for oid in obj_ids]
        non_idx = np.where(non_mask)[0]
        if len(non_idx) > 0:
            ax.scatter(coords[non_idx, 0], coords[non_idx, 1],
                      c="#e0e0e0", s=4, alpha=0.3, edgecolors="none")

        # Plot selected objects
        for oid in selected:
            mask = [o == oid for o in obj_ids]
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            ax.scatter(coords[idx, 0], coords[idx, 1],
                      c=[obj_colors[oid]], s=20, alpha=0.8,
                      edgecolors="white", linewidth=0.3,
                      label=f"{oid} ({obj_to_label.get(oid, '?')})")

        ax.set_title(ext_name, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{PROJECTION.upper()} dim 1")
        if ax == axes[0]:
            ax.set_ylabel(f"{PROJECTION.upper()} dim 2")

    # Legend (first extractor only to avoid duplication)
    handles, labels_legend = axes[0].get_legend_handles_labels()
    if len(handles) <= 20:
        fig.legend(handles, labels_legend, loc="center left",
                   bbox_to_anchor=(1.01, 0.5), frameon=True,
                   fontsize=6, markerscale=1.5)

    fig.suptitle(f"Object Identity — Views of Same Object ({VIS_SPLIT} split)\n"
                 f"(each color = one object, tight clusters = good invariance)",
                 fontweight="bold", y=1.06)

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[SAVED] {output_path}")

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load embeddings for all extractors
    all_embeddings = []
    all_labels     = []
    all_obj_ids    = []
    ext_names      = []

    for ext_name, emb_root, meta_path in EXTRACTORS:
        if not meta_path.exists():
            print(f"[WARN] Missing metadata for {ext_name}, skipping.")
            continue
        print(f"\n[INFO] Loading {ext_name} embeddings...")
        embs, labs, oids = load_all_views(emb_root, meta_path, VIS_SPLIT)
        all_embeddings.append(embs)
        all_labels.append(labs)
        all_obj_ids.append(oids)
        ext_names.append(ext_name)

    if not all_embeddings:
        raise RuntimeError("No embeddings loaded. Check paths.")

    # Project ALL embeddings together for comparable coordinates
    # Concatenate, project, then split back
    print(f"\n[INFO] Projecting all embeddings jointly ({PROJECTION.upper()})...")
    lengths = [e.shape[0] for e in all_embeddings]

   # Normalize embeddings to unit norm (important for cosine-based projection)
    all_normed = []
    for embs in all_embeddings:
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
        all_normed.append(embs / norms)

    # Project each extractor SEPARATELY
    # (different embedding dimensions prevent joint projection)
    all_coords = []
    for i, embs in enumerate(all_normed):
        print(f"\n[INFO] Projecting {ext_names[i]} ({embs.shape[1]}-d)...")
        coords = project_embeddings(embs, method=PROJECTION)
        all_coords.append(coords)

    # Build data tuples
    class_data  = [(name, coords, labs)
                   for name, coords, labs in zip(ext_names, all_coords, all_labels)]
    object_data = [(name, coords, labs)
                   for name, coords, labs in zip(ext_names, all_coords, all_labels)]
    
    # Plot A: Class-level scatter
    print("\n[INFO] Plotting class-level scatter...")
    plot_class_scatter(class_data,
                       OUTPUT_DIR / f"embedding_scatter_class_without_title_{PROJECTION}.png")
    '''

    # Plot B: Object-level identity scatter
    print("[INFO] Plotting object-level identity scatter...")
    plot_object_scatter(object_data, all_obj_ids,
                        OUTPUT_DIR / f"embedding_scatter_object_without_title_{PROJECTION}.png")
    '''
    print("\n[DONE]")


if __name__ == "__main__":
    main()