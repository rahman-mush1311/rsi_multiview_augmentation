"""
RSI Level 2 Computation — Centroid-Based
==========================================
What this script does:
-----------------------
This script computes the Relative Similarity Index (RSI) at Level 2
(intra-species, across age groups) using CENTROID embeddings instead
of single reference embeddings.

Level 2 vs Level 3:
--------------------
  L3: ostracod centroid vs non-ostracod centroids (easy boundary)
  L2: ostracod centroid vs other-AGE-GROUP ostracod centroids (hard boundary)

S_inter_L2 pool construction:
-------------------------------
  For a day-old object → compare against centroids of 2W + 3W + 4W objects
  For a 2W object      → compare against centroids of day-old + 3W + 4W objects
  For a 3W object      → compare against centroids of day-old + 2W + 4W objects
  For a 4W object      → compare against centroids of day-old + 2W + 3W objects

  All splits included in the pool (train + val + test) because the
  feature extractor is frozen and has never seen any of these images.

Computation for each ostracod train object with centroid c(x):
---------------------------------------------------------------
  S_view = mean cosine_sim(c(x), f(x_view_i)) for all views i
           Measures how spread out real views are around the centroid.

  S_inter_L2 = mean cosine_sim(c(x), c(x_j)) for all ostracod objects x_j
               from OTHER age subcategories (across all splits).
               Centroid-to-centroid: stable intra-species baseline.

  S_aug = mean cosine_sim(c(x), f(T_k(x))) for K augmented embeddings
          Loaded from pre-extracted augmented .npy files.

  RSI_L2 = (S_aug - S_inter_L2) / (S_view - S_inter_L2)

Why L2 is harder than L3:
--------------------------
  S_inter_L2 > S_inter_L3 because same-species-different-age objects are
  morphologically more similar than different species entirely.
  This shrinks the denominator (S_view - S_inter), making RSI more
  sensitive to augmentation disruption.

This script is MODEL-AGNOSTIC: no feature extractor model is loaded.
To switch between ResNet50, ViT, or DINOv2, just change the paths.

Output:
    results/rsi_level2_centroid_train.csv
    columns: object_id, category, subcategory, aug_type, intensity,
             K, n_views, S_view_centroid, S_inter_L2_centroid,
             S_aug_centroid, RSI_L2_centroid
"""

import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict, Counter
from tqdm import tqdm

# ──────────────────────────────────────────────
# CONFIG — update paths to match your machine and extractor
#
# For ResNet50:
#   EMBEDDINGS_ROOT = .../embeddings/resnet50
#   AUG_ROOT        = .../embeddings/augmented
#   METADATA_PATH   = .../embeddings/metadata.json
#   LOW_VIEW_PATH   = .../embeddings/low_view_objects.txt
#
# For ViT-B/16:
#   EMBEDDINGS_ROOT = .../embeddings/vit_b16
#   AUG_ROOT        = .../embeddings/vit_b16_augmented
#   METADATA_PATH   = .../embeddings/vit_b16_metadata.json
#   LOW_VIEW_PATH   = .../embeddings/vit_b16_low_view_objects.txt
#
# For DINOv2:
#   EMBEDDINGS_ROOT = .../embeddings/dinov2_b14
#   AUG_ROOT        = .../embeddings/dinov2_b14_augmented
#   METADATA_PATH   = .../embeddings/dinov2_b14_metadata.json
#   LOW_VIEW_PATH   = .../embeddings/dinov2_b14_low_view_objects.txt
# ──────────────────────────────────────────────
EMBEDDINGS_ROOT = Path("data/age_group_experiment_data")
AUG_ROOT        = Path("data/age_group_experiment_data")
METADATA_PATH   = Path("data/age_group_experiment_data.json")
LOW_VIEW_PATH   = Path("data/age_group_experiment_data.txt")
OUTPUT_PATH     = Path("data/age_group_experiment_data.csv")

EVAL_SPLIT = "train"

# Minimum denominator threshold for RSI stability.
# Objects where (S_view - S_inter) < MIN_DENOMINATOR are flagged as
# "unstable" — their RSI is mathematically valid but meaningless because
# the feature extractor cannot distinguish "same object from different
# viewpoint" from "different age group object." RSI blows up (hundreds
# or negative hundreds) when this gap is near zero.
#
# These objects are saved to the CSV with RSI = None and a flag column,
# so you can inspect them. Summary statistics exclude them.
MIN_DENOMINATOR = 0.05

# Augmentation grid — must match extract_augmented_embeddings.py
AUG_CONFIG = {
    "rotation"   : {"intensities": [15, 45, 90, 180],         "K": 10},
    "brightness" : {"intensities": [0.2, 0.5, 0.8],           "K": 10},
    "contrast"   : {"intensities": [0.2, 0.5, 0.8],           "K": 10},
    "flip"       : {"intensities": ["horizontal", "vertical"], "K": 1 },
    "blur"       : {"intensities": [0.5, 1.0, 2.0],           "K": 10},
    "random_crop": {"intensities": [0.9, 0.7, 0.5],           "K": 10},
}

# ──────────────────────────────────────────────
# UTILITY
# ──────────────────────────────────────────────
def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

def aug_filename(aug_type, intensity):
    intensity_str = str(intensity).replace(".", "_")
    return f"{aug_type}_{intensity_str}.npy"

# ──────────────────────────────────────────────
# LOAD METADATA
# ──────────────────────────────────────────────
def load_metadata():
    with open(METADATA_PATH) as f:
        metadata = json.load(f)

    low_view_objects = set()
    if LOW_VIEW_PATH.exists():
        with open(LOW_VIEW_PATH) as f:
            low_view_objects = {line.strip() for line in f if line.strip()}
        print(f"[INFO] {len(low_view_objects)} low-view objects loaded.")

    return metadata, low_view_objects

# ──────────────────────────────────────────────
# LOAD ALL VIEW EMBEDDINGS AND COMPUTE CENTROIDS
# ──────────────────────────────────────────────
def load_centroids_and_views(metadata):
    """
    For each object, load all view embeddings and compute:
      - centroid: mean of all view embeddings (d-dimensional vector)
      - all_views: full (N_views, d) array (needed for S_view)

    Returns:
      centroids:  dict  object_id → centroid vector (d,)
      all_views:  dict  object_id → array (N_views, d)
    """
    centroids = {}
    all_views = {}

    for rec in metadata:
        npy_path = (
            EMBEDDINGS_ROOT
            / rec["split"]
            / rec["category"]
            / rec["subcategory"]
            / f"{rec['object_id']}.npy"
        )
        if not npy_path.exists():
            warnings.warn(f"[WARN] Missing .npy for {rec['object_id']}, skipping.")
            continue

        embeddings = np.load(npy_path)                          # (N_views, d)
        centroids[rec["object_id"]] = embeddings.mean(axis=0)   # (d,)
        all_views[rec["object_id"]] = embeddings

    print(f"[INFO] Loaded centroids for {len(centroids)} objects.")
    return centroids, all_views

# ──────────────────────────────────────────────
# BUILD S_inter_L2 CENTROID LOOKUP
# ──────────────────────────────────────────────
def build_inter_l2_centroid_lookup(metadata, centroids):
    """
    For each ostracod subcategory (age group), collect CENTROIDS from
    ALL OTHER ostracod subcategories across all splits.

    Returns dict: subcategory → list of centroid vectors from other subcats

    Example:
        lookup["day-old"] → centroids of all 2W + 3W + 4W objects
        lookup["2W"]      → centroids of all day-old + 3W + 4W objects
        lookup["3W"]      → centroids of all day-old + 2W + 4W objects
        lookup["4W"]      → centroids of all day-old + 2W + 3W objects
    """
    # Group ostracod centroids by subcategory
    subcat_to_centroids = defaultdict(list)
    for rec in metadata:
        if rec["category"] != "ostracod":
            continue
        if rec["object_id"] not in centroids:
            continue
        subcat_to_centroids[rec["subcategory"]].append(
            centroids[rec["object_id"]]
        )

    all_subcats = list(subcat_to_centroids.keys())
    print(f"[INFO] Ostracod subcategories found: {sorted(all_subcats)}")

    # For each subcategory, collect centroids from ALL OTHER subcategories
    lookup = {}
    for subcat in all_subcats:
        other_centroids = []
        for other_subcat in all_subcats:
            if other_subcat == subcat:
                continue   # exclude own subcategory
            other_centroids.extend(subcat_to_centroids[other_subcat])
        lookup[subcat] = other_centroids
        print(f"[INFO] S_inter_L2 centroid pool for {subcat:<10}: "
              f"{len(other_centroids)} objects from "
              f"{[s for s in all_subcats if s != subcat]}")

    return lookup

# ──────────────────────────────────────────────
# COMPUTE S_view (centroid-based)
# ──────────────────────────────────────────────
def compute_s_view_centroid(centroid, all_view_embeddings, object_id, low_view_objects):
    """
    Average cosine similarity between the object CENTROID and each
    individual view embedding.

    Measures how spread out the real views are around the centroid.

    Returns None if object has too few views.
    """
    if object_id in low_view_objects:
        return None

    n_views = all_view_embeddings.shape[0]
    if n_views < 2:
        return None

    sims = [cosine_similarity(centroid, all_view_embeddings[i])
            for i in range(n_views)]
    return float(np.mean(sims))

# ──────────────────────────────────────────────
# COMPUTE S_inter_L2 (centroid-based)
# ──────────────────────────────────────────────
def compute_s_inter_l2_centroid(centroid, other_subcat_centroids):
    """
    Average cosine similarity between this object's CENTROID and the
    CENTROIDS of all ostracod objects from OTHER age subcategories.

    e.g. for a day-old object:
        compare centroid against all 2W + 3W + 4W centroids

    Centroid-to-centroid comparison gives a more stable inter-age-group
    baseline than single-reference-to-single-reference.
    """
    if not other_subcat_centroids:
        return None
    sims = [cosine_similarity(centroid, other_c)
            for other_c in other_subcat_centroids]
    return float(np.mean(sims))

# ──────────────────────────────────────────────
# COMPUTE S_aug (centroid-based, from pre-extracted files)
# ──────────────────────────────────────────────
def compute_s_aug_centroid(centroid, aug_npy_path):
    """
    Average cosine similarity between this object's CENTROID and
    pre-extracted augmented embeddings loaded from .npy file.

    Returns None if the augmented .npy file doesn't exist.
    """
    if not aug_npy_path.exists():
        return None

    aug_embeddings = np.load(aug_npy_path)   # (K, d)
    sims = [cosine_similarity(centroid, aug_embeddings[i])
            for i in range(aug_embeddings.shape[0])]
    return float(np.mean(sims))

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load metadata and low-view list
    metadata, low_view_objects = load_metadata()

    # 2. Load all view embeddings and compute centroids
    centroids, all_views = load_centroids_and_views(metadata)

    # 3. Build S_inter_L2 centroid lookup
    inter_l2_lookup = build_inter_l2_centroid_lookup(metadata, centroids)

    # 4. Get ostracod train records
    ostracod_records = [
        rec for rec in metadata
        if rec["split"] == EVAL_SPLIT
        and rec["category"] == "ostracod"
        and rec["object_id"] in centroids
    ]
    print(f"[INFO] Ostracod {EVAL_SPLIT} objects: {len(ostracod_records)}")

    # Sanity check — object count per subcategory
    subcat_counts = Counter(rec["subcategory"] for rec in ostracod_records)
    for subcat, count in sorted(subcat_counts.items()):
        pool_size = len(inter_l2_lookup.get(subcat, []))
        print(f"  {subcat:<12}: {count} objects to evaluate | "
              f"S_inter centroid pool = {pool_size} objects")

    # 5. Pre-compute denominator per object to identify unstable objects
    #    before entering the augmentation loop
    denom_info = {}   # object_id → {"s_view", "s_inter", "denom", "stable"}
    n_unstable = 0
    unstable_by_subcat = Counter()

    for rec in ostracod_records:
        object_id   = rec["object_id"]
        subcategory = rec["subcategory"]
        centroid    = centroids[object_id]
        views       = all_views[object_id]

        s_view = compute_s_view_centroid(
            centroid, views, object_id, low_view_objects)

        other_centroids = inter_l2_lookup.get(subcategory, [])
        s_inter = compute_s_inter_l2_centroid(centroid, other_centroids)

        if s_view is not None and s_inter is not None:
            denom = s_view - s_inter
            stable = abs(denom) >= MIN_DENOMINATOR
        else:
            denom = None
            stable = False

        if not stable:
            n_unstable += 1
            unstable_by_subcat[subcategory] += 1

        denom_info[object_id] = {
            "s_view"  : s_view,
            "s_inter" : s_inter,
            "denom"   : denom,
            "stable"  : stable,
        }

    # Report unstable objects
    n_total_objects = len(ostracod_records)
    n_stable_objects = n_total_objects - n_unstable
    print(f"\n[INFO] Denominator stability check (threshold = {MIN_DENOMINATOR}):")
    print(f"  Stable objects   : {n_stable_objects}/{n_total_objects}")
    print(f"  Unstable objects : {n_unstable}/{n_total_objects}")
    if n_unstable > 0:
        print(f"  Unstable by subcategory:")
        for subcat in sorted(unstable_by_subcat.keys()):
            total_in_subcat = subcat_counts[subcat]
            unstable_count  = unstable_by_subcat[subcat]
            print(f"    {subcat:<12}: {unstable_count}/{total_in_subcat} objects "
                  f"({100*unstable_count/total_in_subcat:.1f}%) — "
                  f"S_view ≈ S_inter, identity signal too weak for RSI")

    # 6. Main RSI computation loop
    rows = []
    n_aug_missing = 0

    for rec in tqdm(ostracod_records, desc="Computing RSI L2 (centroid)"):

        object_id   = rec["object_id"]
        subcategory = rec["subcategory"]
        centroid    = centroids[object_id]
        views       = all_views[object_id]
        n_views     = views.shape[0]

        info    = denom_info[object_id]
        s_view  = info["s_view"]
        s_inter = info["s_inter"]
        stable  = info["stable"]

        if s_inter is None:
            continue

        # Loop over every augmentation type and intensity
        for aug_type, cfg in AUG_CONFIG.items():
            for intensity in cfg["intensities"]:
                k = cfg["K"]

                # Load pre-extracted augmented embeddings
                aug_npy_path = (
                    AUG_ROOT
                    / rec["split"]
                    / rec["category"]
                    / rec["subcategory"]
                    / rec["object_id"]
                    / aug_filename(aug_type, intensity)
                )

                s_aug = compute_s_aug_centroid(centroid, aug_npy_path)

                if s_aug is None:
                    n_aug_missing += 1
                    continue

                # RSI — only compute for stable objects
                if stable and s_view is not None:
                    denominator = s_view - s_inter
                    rsi = (s_aug - s_inter) / denominator
                else:
                    rsi = None

                rows.append({
                    "object_id"            : object_id,
                    "category"             : rec["category"],
                    "subcategory"          : subcategory,
                    "aug_type"             : aug_type,
                    "intensity"            : str(intensity),
                    "K"                    : k,
                    "n_views"              : n_views,
                    "S_view_centroid"      : round(s_view, 6) if s_view is not None else None,
                    "S_inter_L2_centroid"  : round(s_inter, 6),
                    "S_aug_centroid"       : round(s_aug, 6),
                    "denominator"          : round(s_view - s_inter, 6) if s_view is not None else None,
                    "stable"               : stable,
                    "RSI_L2_centroid"      : round(rsi, 6) if rsi is not None else None,
                })

    # 7. Save results (ALL objects — stable and unstable)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n[DONE] RSI Level 2 (centroid) results saved → {OUTPUT_PATH}")
    print(f"       Total rows: {len(df)}")
    print(f"       Stable rows : {df['stable'].sum()}")
    print(f"       Unstable rows: {(~df['stable']).sum()} (RSI = None)")

    if n_aug_missing > 0:
        print(f"[WARN] {n_aug_missing} augmented .npy files were missing. "
              f"Run the augmented embedding extraction script first.")

    # 8. Summary statistics — STABLE OBJECTS ONLY
    df_stable = df[df["stable"] == True].copy()

    if len(df_stable) == 0:
        print("\n[WARN] No stable objects — cannot compute RSI summary.")
        print("       Try lowering MIN_DENOMINATOR threshold.")
        return

    print(f"\n{'='*65}")
    print(f"  RSI SUMMARY — STABLE OBJECTS ONLY")
    print(f"  (excluded {n_unstable} objects where S_view - S_inter < {MIN_DENOMINATOR})")
    print(f"{'='*65}")

    print("\n── Mean RSI_L2 (centroid) per augmentation type and intensity ──")
    print(df_stable.groupby(["aug_type", "intensity"])["RSI_L2_centroid"]
            .mean().round(4).to_string())

    print("\n── Mean RSI_L2 (centroid) per subcategory ──")
    print(df_stable.groupby("subcategory")["RSI_L2_centroid"]
            .mean().round(4).to_string())

    # 9. Mean S values for sanity check (stable objects only)
    print("\n── Mean similarity values (stable objects only) ──")
    print(f"  S_view_centroid     : {df_stable['S_view_centroid'].mean():.4f}")
    print(f"  S_inter_L2_centroid : {df_stable['S_inter_L2_centroid'].mean():.4f}")
    print(f"  S_aug_centroid      : {df_stable['S_aug_centroid'].mean():.4f}")
    print(f"  Mean denominator    : {df_stable['denominator'].mean():.4f}")
    print(f"  Min denominator     : {df_stable['denominator'].min():.4f}")
    print(f"  Expected ordering   : S_view > S_aug > S_inter")
    print(f"  Actual              : {df_stable['S_view_centroid'].mean():.4f} > "
          f"{df_stable['S_aug_centroid'].mean():.4f} > "
          f"{df_stable['S_inter_L2_centroid'].mean():.4f}")

    # 10. Denominator distribution per subcategory
    print("\n── Denominator (S_view - S_inter) per subcategory (ALL objects) ──")
    for subcat in sorted(subcat_counts.keys()):
        subcat_df = df[df["subcategory"] == subcat]
        if len(subcat_df) == 0:
            continue
        # Get unique objects (denominator is same across all aug rows for an object)
        obj_denoms = subcat_df.drop_duplicates("object_id")["denominator"]
        n_stable_in_subcat = subcat_df.drop_duplicates("object_id")["stable"].sum()
        n_total_in_subcat  = len(obj_denoms)
        print(f"  {subcat:<12}: mean={obj_denoms.mean():.4f}  "
              f"min={obj_denoms.min():.4f}  max={obj_denoms.max():.4f}  "
              f"stable={n_stable_in_subcat}/{n_total_in_subcat}")

    # 11. L2-specific note
    print(f"\n── L2 vs L3 indicator ──")
    print(f"  S_inter_L2 should be HIGHER than S_inter_L3 because")
    print(f"  same-species-different-age is harder to distinguish than")
    print(f"  ostracod-vs-non-ostracod.")
    print(f"  Mean S_inter_L2_centroid (stable): "
          f"{df_stable['S_inter_L2_centroid'].mean():.4f}")


if __name__ == "__main__":
    main()


