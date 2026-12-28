"""
Augmented Embedding Extraction Script
=======================================
What this script does:
-----------------------
For each object in the TRAIN split only:
    1. Load the reference image (raw PNG)
    2. Apply every augmentation type × every intensity × K draws
    3. Pass each augmented image through frozen ResNet50
    4. Save embeddings to .npy files

Why train split only?
----------------------
Augmentation is only applied during training to induce invariance.
Val and test splits are evaluated on clean unaugmented data — this
is standard practice and keeps evaluation honest.

Output folder structure:
    embeddings/augmented/
        train/
            ostracod/
                day-old/
                    Object_XXX/
                        rotation_15.npy       shape: (10, 2048)  K=10 draws
                        rotation_45.npy       shape: (10, 2048)
                        rotation_90.npy       shape: (10, 2048)
                        rotation_180.npy      shape: (10, 2048)
                        brightness_0.2.npy    shape: (10, 2048)
                        ...
                        flip_horizontal.npy   shape: (1, 2048)   K=1
                        flip_vertical.npy     shape: (1, 2048)
                        blur_0.5.npy          shape: (10, 2048)
                        random_crop_0.9.npy   shape: (10, 2048)
                        ...

Each .npy file contains K embeddings for one aug_type + intensity combination.
Resume-safe: skips already-extracted files.
"""

import json
import random
import warnings
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from tqdm import tqdm

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
METADATA_PATH   = Path("data/age_group_experiment_data.json")
AUG_OUTPUT_ROOT = Path("data/age_group_experiment_data")

# Only extract for train split
EXTRACT_SPLIT = "train"

AUG_CONFIG = {
    "rotation"   : {"intensities": [15, 45, 90, 180],         "K": 10},
    "brightness" : {"intensities": [0.2, 0.5, 0.8],           "K": 10},
    "contrast"   : {"intensities": [0.2, 0.5, 0.8],           "K": 10},
    "flip"       : {"intensities": ["horizontal", "vertical"], "K": 1 },
    "blur"       : {"intensities": [0.5, 1.0, 2.0],           "K": 10},
    "random_crop": {"intensities": [0.9, 0.7, 0.5],           "K": 10},
}

# ──────────────────────────────────────────────
# DEVICE
# ──────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")
    warnings.warn("CUDA not available — falling back to CPU.")

# ──────────────────────────────────────────────
# PADDING TRANSFORM — identical to extraction script
# ──────────────────────────────────────────────
class PadToSquareThenResize:
    def __init__(self, target_size=224, fill=0):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img):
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

BASE_TRANSFORM = T.Compose([
    PadToSquareThenResize(target_size=224, fill=0),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])

# ──────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────
def build_resnet50_extractor():
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model = nn.Sequential(*list(model.children())[:-1])
    model.eval()
    model.to(DEVICE)
    print("[INFO] ResNet50 extractor loaded.")
    return model

# ──────────────────────────────────────────────
# AUGMENTATION FUNCTIONS
# ──────────────────────────────────────────────
def apply_rotation(img, intensity):
    angle = random.uniform(-intensity, intensity)
    return TF.rotate(img, angle)

def apply_brightness(img, intensity):
    factor = random.uniform(1 - intensity, 1 + intensity)
    factor = max(0.1, min(2.0, factor))
    return TF.adjust_brightness(img, factor)

def apply_contrast(img, intensity):
    factor = random.uniform(1 - intensity, 1 + intensity)
    factor = max(0.1, min(2.0, factor))
    return TF.adjust_contrast(img, factor)

def apply_flip(img, intensity):
    if intensity == "horizontal":
        return TF.hflip(img)
    return TF.vflip(img)

def apply_blur(img, intensity):
    kernel_size = max(3, int(6 * intensity) | 1)
    return TF.gaussian_blur(img, kernel_size=[kernel_size, kernel_size],
                            sigma=intensity)

def apply_random_crop(img, intensity):
    w, h   = img.size
    crop_w = max(1, int(w * intensity))
    crop_h = max(1, int(h * intensity))
    left   = random.randint(0, w - crop_w)
    top    = random.randint(0, h - crop_h)
    img    = TF.crop(img, top, left, crop_h, crop_w)
    return img.resize((w, h), Image.BILINEAR)

AUG_FUNCTIONS = {
    "rotation"   : apply_rotation,
    "brightness" : apply_brightness,
    "contrast"   : apply_contrast,
    "flip"       : apply_flip,
    "blur"       : apply_blur,
    "random_crop": apply_random_crop,
}

# ──────────────────────────────────────────────
# EMBEDDING UTILITY
# ──────────────────────────────────────────────
def embed_image(model, img):
    """Convert a PIL image to a 2048-d numpy embedding."""
    tensor = BASE_TRANSFORM(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = model(tensor)
    return feat.squeeze().cpu().numpy()

# ──────────────────────────────────────────────
# FILENAME HELPER
# ──────────────────────────────────────────────
def aug_filename(aug_type, intensity):
    """
    Convert aug_type + intensity to a safe filename.
    e.g. rotation + 15    → rotation_15.npy
         flip + horizontal → flip_horizontal.npy
         blur + 0.5        → blur_0.5.npy
    """
    intensity_str = str(intensity).replace(".", "_")
    return f"{aug_type}_{intensity_str}.npy"

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    AUG_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Load metadata
    with open(METADATA_PATH) as f:
        metadata = json.load(f)

    # Filter to train split only
    train_records = [r for r in metadata if r["split"] == EXTRACT_SPLIT]
    print(f"[INFO] Train objects to augment: {len(train_records)}")

    # Count total .npy files to extract
    total_files = sum(
        len(cfg["intensities"])
        for cfg in AUG_CONFIG.values()
    ) * len(train_records)
    print(f"[INFO] Total .npy files to extract: {total_files} "
          f"({len(train_records)} objects × "
          f"{sum(len(c['intensities']) for c in AUG_CONFIG.values())} aug combos)")

    # Build model
    model = build_resnet50_extractor()

    skipped = 0
    extracted = 0

    for rec in tqdm(train_records, desc="Extracting augmented embeddings"):
        ref_img_path = rec["view_paths"][rec["reference_idx"]]

        # Output folder for this object
        obj_out_dir = (
            AUG_OUTPUT_ROOT
            / rec["split"]
            / rec["category"]
            / rec["subcategory"]
            / rec["object_id"]
        )
        obj_out_dir.mkdir(parents=True, exist_ok=True)

        # Load reference image once — reuse for all augmentations
        try:
            ref_img = Image.open(ref_img_path).convert("RGB")
        except Exception as e:
            warnings.warn(f"[ERROR] Cannot open {ref_img_path}: {e}")
            continue

        # Loop over every augmentation type and intensity
        for aug_type, cfg in AUG_CONFIG.items():
            aug_fn = AUG_FUNCTIONS[aug_type]

            for intensity in cfg["intensities"]:
                k        = cfg["K"]
                out_path = obj_out_dir / aug_filename(aug_type, intensity)

                # Resume-safe: skip if already extracted
                if out_path.exists():
                    skipped += 1
                    continue

                # Generate K augmented embeddings
                aug_embeddings = []
                for _ in range(k):
                    aug_img = aug_fn(ref_img, intensity)
                    emb     = embed_image(model, aug_img)
                    aug_embeddings.append(emb)

                # Save as (K, 2048) array
                np.save(out_path, np.array(aug_embeddings))
                extracted += 1

    print(f"\n[DONE] Extracted: {extracted} files | Skipped (already exist): {skipped}")
    print(f"       Augmented embeddings saved -> {AUG_OUTPUT_ROOT}")

    # Print storage summary
    all_npy = list(AUG_OUTPUT_ROOT.rglob("*.npy"))
    total_mb = sum(f.stat().st_size for f in all_npy) / (1024 * 1024)
    print(f"       Total .npy files: {len(all_npy)}")
    print(f"       Total storage   : {total_mb:.1f} MB")


if __name__ == "__main__":
    main()