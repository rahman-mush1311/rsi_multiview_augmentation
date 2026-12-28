"""
ViT-B/16 Embedding Extraction Script
======================================
Mirrors resnet50_extract_embedding.py but uses a Vision Transformer (ViT-B/16)
with ImageNet-supervised pretrained weights.

Key differences from ResNet50 version:
  - Model: ViT-B/16 instead of ResNet50
  - Embedding: 768-d CLS token (vs 2048-d global average pool)
  - Head removal: model.heads = Identity() (vs nn.Sequential slicing)
  - Output shape: model(x) → (B, 768) directly (no spatial dims to squeeze)

Dataset structure expected:
    dataset_clean/{split}/{category}/{subcategory}/Object_XXX/*.png

Output structure:
    embeddings/vit_b16/{split}/{category}/{subcategory}/Object_XXX.npy
    embeddings/vit_b16_metadata.json
    embeddings/vit_b16_low_view_objects.txt

Each .npy file has shape (N_views, 768).
metadata.json records per-object info including reference_idx and low_view_flag.
"""

import json
import warnings
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ──────────────────────────────────────────────
# CONFIG — update these paths to match your machine
# ──────────────────────────────────────────────
DATASET_ROOT   = Path("data/age_group_experiment_data")
OUTPUT_ROOT    = Path("data/age_group_experiment_data/vit_b16")
METADATA_PATH  = Path("data/age_group_experiment_data/vit_b16_metadata.json")
LOW_VIEW_PATH  = Path("data/age_group_experiment_data/vit_b16_low_view_objects.txt")

LOW_VIEW_THRESHOLD = 3   # objects with fewer views than this are flagged
BATCH_SIZE         = 32  # reduce if you hit GPU out-of-memory
NUM_WORKERS        = 0   # keep 0 on Windows to avoid multiprocessing issues
EMBEDDING_DIM      = 768 # ViT-B/16 CLS token dimension

# ──────────────────────────────────────────────
# PADDING TRANSFORM
# Identical to ResNet50 version — pad to square, resize to 224×224.
# ViT-B/16 also expects 224×224 input with ImageNet normalisation.
# ──────────────────────────────────────────────
class PadToSquareThenResize:
    def __init__(self, target_size: int = 224, fill: int = 0):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        L = max(w, h)
        pad_left   = (L - w) // 2
        pad_right  = L - w - pad_left
        pad_top    = (L - h) // 2
        pad_bottom = L - h - pad_top
        img = TF.pad(img, [pad_left, pad_top, pad_right, pad_bottom],
                     fill=self.fill)
        img = img.resize((self.target_size, self.target_size), Image.BILINEAR)
        return img

TRANSFORM = T.Compose([
    PadToSquareThenResize(target_size=224, fill=0),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])

# ──────────────────────────────────────────────
# DEVICE
# ──────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")
    warnings.warn("CUDA not available — falling back to CPU. This will be slow.")

# ──────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────
def build_vit_extractor():
    """
    Load pretrained ViT-B/16 and remove the classification head → 768-d output.

    torchvision's ViT forward pass:
        1. Patch embedding + positional encoding
        2. Prepend CLS token
        3. Transformer encoder (12 layers) + LayerNorm
        4. Extract CLS token (index 0) → 768-d
        5. Classification head (model.heads) → 1000 classes

    By replacing model.heads with Identity(), the forward pass returns
    the 768-d CLS token embedding directly.
    """
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    model.heads = nn.Identity()   # remove classification head
    model.eval()
    model.to(DEVICE)
    print("[INFO] ViT-B/16 loaded (768-d extractor, classification head removed)")
    return model

# ──────────────────────────────────────────────
# DATASET SCANNING
# ──────────────────────────────────────────────
def scan_dataset(root):
    """
    Walk dataset root and collect one record per Object_XXX folder.
    Expected structure: root/{split}/{category}/{subcategory}/Object_XXX/
    """
    records = []
    for split_dir in sorted(root.iterdir()):
        if not split_dir.is_dir():
            continue
        split = split_dir.name

        for cat_dir in sorted(split_dir.iterdir()):
            if not cat_dir.is_dir():
                continue
            category = cat_dir.name

            for subcat_dir in sorted(cat_dir.iterdir()):
                if not subcat_dir.is_dir():
                    continue
                subcategory = subcat_dir.name

                for obj_dir in sorted(subcat_dir.iterdir()):
                    if not obj_dir.is_dir():
                        continue
                    object_id = obj_dir.name

                    # Sort alphabetically for deterministic reference selection
                    view_paths = sorted(obj_dir.glob("*.png"))
                    if not view_paths:
                        warnings.warn(f"[WARN] No PNGs in {obj_dir}, skipping.")
                        continue

                    n_views       = len(view_paths)
                    reference_idx = n_views // 2     # median frame = reference

                    records.append({
                        "object_id"    : object_id,
                        "split"        : split,
                        "category"     : category,
                        "subcategory"  : subcategory,
                        "folder_path"  : str(obj_dir),
                        "view_paths"   : [str(p) for p in view_paths],
                        "n_views"      : n_views,
                        "reference_idx": reference_idx,
                        "low_view_flag": n_views < LOW_VIEW_THRESHOLD,
                    })

    print(f"[INFO] Scanned {len(records)} object folders.")
    return records

# ──────────────────────────────────────────────
# PER-OBJECT DATASET
# ──────────────────────────────────────────────
class ObjectViewDataset(Dataset):
    """Loads all views for a single object."""
    def __init__(self, view_paths, transform):
        self.paths     = view_paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)

# ──────────────────────────────────────────────
# EMBEDDING EXTRACTION
# ──────────────────────────────────────────────
def extract_object_embeddings(model, view_paths):
    """
    Extract embeddings for all views of one object.
    Returns array of shape (N_views, 768).

    Unlike ResNet50 which outputs (B, 2048, 1, 1) requiring spatial squeezing,
    ViT with heads removed outputs (B, 768) directly — no squeeze needed.
    """
    ds = ObjectViewDataset(view_paths, TRANSFORM)
    loader = DataLoader(
        ds,
        batch_size=min(BATCH_SIZE, len(ds)),
        num_workers=NUM_WORKERS,
        pin_memory=True,
        shuffle=False,
    )

    all_embeddings = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            feats = model(batch)                     # (B, 768) — CLS token
            all_embeddings.append(feats.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)    # (N_views, 768)

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    # 1. Scan dataset
    records = scan_dataset(DATASET_ROOT)
    if not records:
        raise RuntimeError(f"No object folders found under {DATASET_ROOT}. "
                           "Check DATASET_ROOT path.")

    # 2. Build model
    model = build_vit_extractor()

    # 3. Extract and save embeddings per object
    failed = []
    for rec in tqdm(records, desc="Extracting ViT-B/16 embeddings"):
        out_dir = (
            OUTPUT_ROOT
            / rec["split"]
            / rec["category"]
            / rec["subcategory"]
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{rec['object_id']}.npy"

        # Skip already-extracted objects (resume-safe)
        if out_path.exists():
            continue

        try:
            embeddings = extract_object_embeddings(model, rec["view_paths"])
            np.save(out_path, embeddings)
        except Exception as e:
            warnings.warn(f"[ERROR] Failed on {rec['object_id']}: {e}")
            failed.append(rec["object_id"])
            continue

    # 4. Save metadata.json
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METADATA_PATH, "w") as f:
        json.dump(records, f, indent=2)
    print(f"[INFO] Metadata saved → {METADATA_PATH}")

    # 5. Save low_view_objects.txt
    low_view = [rec["object_id"] for rec in records if rec["low_view_flag"]]
    with open(LOW_VIEW_PATH, "w") as f:
        f.write("\n".join(low_view))
    print(f"[INFO] Low-view objects ({len(low_view)}) saved → {LOW_VIEW_PATH}")

    # 6. Final summary
    total   = len(records)
    success = total - len(failed)
    print(f"\n[DONE] Extracted {success}/{total} objects successfully.")
    print(f"       Embedding dim: {EMBEDDING_DIM}")
    print(f"       Model: ViT-B/16 (ImageNet1K_V1 supervised)")
    if failed:
        print(f"[WARN] Failed objects ({len(failed)}): {failed}")


if __name__ == "__main__":
    main()