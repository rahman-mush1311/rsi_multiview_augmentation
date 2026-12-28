"""
Age Group Classification: day-old, 2W, 3W, 4W, non-ostracod
Strategy: Multi-View (MV)
=============================================================
What this script does:
-----------------------
1. Loads ALL view embeddings from .npy files for each object
2. Averages all view embeddings into ONE vector per object
       Object_001.npy → (N_views, 2048) → mean → (2048,)
3. Labels each object with one of 5 classes:
       0 → day-old
       1 → 2W
       2 → 3W
       3 → 4W
       4 → non-ostracod
4. Trains two classifiers on top of 2048-d averaged embeddings:
     Linear : Linear(2048 → 5)
     MLP    : Linear(2048→512)→ReLU→Dropout→Linear(512→128)→ReLU→Dropout→Linear(128→5)
5. Uses train split for training, val split for loss monitoring + early stopping
6. Evaluates both models on train and test splits:
     - Accuracy, Precision, Recall, F1 (macro averaged)
     - Per-class Precision, Recall, F1
     - Confusion matrix
     - Side by side comparison

Output:
    results/mv_age_classification_results.csv
    results/mv_age_classification_summary.txt
"""

import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, classification_report)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
EMBEDDINGS_ROOT = Path("data/age_group_experiment_data")
METADATA_PATH   = Path("data/age_group_experiment_data.json")
RESULTS_DIR     = Path("data/age_group_experiment_data")

EPOCHS              = 100
BATCH_SIZE          = 32
LEARNING_RATE       = 1e-3
DROPOUT             = 0.3
EARLY_STOP_PATIENCE = 10
EMBEDDING_DIM       = 2048
NUM_CLASSES         = 5

# Class label mapping — subcategory name → integer class index
LABEL_MAP = {
    "day-old": 0,
    "2W"     : 1,
    "3W"     : 2,
    "4W"     : 3,
    "NO"     : 4,
}
CLASS_NAMES = ["day-old", "2W", "3W", "4W", "non-ostracod"]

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
# LABEL HELPER
# ──────────────────────────────────────────────
def get_label(rec):
    subcat = rec["subcategory"]
    if subcat in LABEL_MAP:
        return LABEL_MAP[subcat]
    warnings.warn(f"[WARN] Unrecognised subcategory '{subcat}' "
                  f"for {rec['object_id']} — skipping.")
    return None

# ──────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────
class MVEmbeddingDataset(Dataset):
    """
    Multi-View 5-class dataset.
    For each object, loads ALL view embeddings and averages into
    one 2048-d vector. Label is one of 5 age/species classes.
    """
    def __init__(self, records, embeddings_root):
        self.data    = []
        n_views_list = []

        for rec in records:
            label = get_label(rec)
            if label is None:
                continue

            npy_path = (
                embeddings_root
                / rec["split"]
                / rec["category"]
                / rec["subcategory"]
                / f"{rec['object_id']}.npy"
            )
            if not npy_path.exists():
                warnings.warn(f"[WARN] Missing .npy for {rec['object_id']}, "
                              f"skipping.")
                continue

            embeddings = np.load(npy_path)                  # (N_views, 2048)
            n_views    = embeddings.shape[0]
            avg_emb    = embeddings.mean(axis=0).astype(np.float32)  # (2048,)

            n_views_list.append(n_views)
            self.data.append({
                "embedding"  : avg_emb,
                "label"      : label,
                "object_id"  : rec["object_id"],
                "category"   : rec["category"],
                "subcategory": rec["subcategory"],
                "n_views"    : n_views,
            })

        if n_views_list:
            print(f"  Loaded {len(self.data)} objects | "
                  f"avg views: {np.mean(n_views_list):.1f} | "
                  f"min: {min(n_views_list)} max: {max(n_views_list)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return (
            torch.tensor(item["embedding"], dtype=torch.float32),
            torch.tensor(item["label"],     dtype=torch.long),
        )

# ──────────────────────────────────────────────
# MODELS
# ──────────────────────────────────────────────
class LinearClassifier(nn.Module):
    """Single linear layer → 5 classes (raw logits)."""
    def __init__(self, input_dim=2048, num_classes=5):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


class MLPClassifier(nn.Module):
    """3-layer MLP → 5 classes (raw logits)."""
    def __init__(self, input_dim=2048, num_classes=5, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)

# ──────────────────────────────────────────────
# TRAINING
# ──────────────────────────────────────────────
def train_model(model, train_loader, val_loader, model_name):
    """
    Train multiclass classifier with CrossEntropyLoss and early stopping.
    Restores best val loss weights when done.
    """
    optimizer        = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion        = nn.CrossEntropyLoss()
    model.to(DEVICE)

    best_val_loss    = float("inf")
    patience_counter = 0
    best_state       = None

    print(f"\n-- Training {model_name} -------------------------------------------")
    print(f"  {'Epoch':<8} {'Train Loss':<14} {'Val Loss':<14} {'Status'}")
    print(f"  {'-'*55}")

    for epoch in range(1, EPOCHS + 1):

        # Train
        model.train()
        train_losses = []
        for embeddings, labels in train_loader:
            embeddings, labels = embeddings.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(embeddings)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        # Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for embeddings, labels in val_loader:
                embeddings, labels = embeddings.to(DEVICE), labels.to(DEVICE)
                logits = model(embeddings)
                loss   = criterion(logits, labels)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss   = np.mean(val_losses)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            best_state       = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            status = "improved"
        else:
            patience_counter += 1
            status = f"no improvement ({patience_counter}/{EARLY_STOP_PATIENCE})"

        if epoch % 10 == 0 or patience_counter == EARLY_STOP_PATIENCE:
            print(f"  {epoch:<8} {train_loss:<14.6f} {val_loss:<14.6f} {status}")

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\n  Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    print(f"  Best val loss: {best_val_loss:.6f}")
    return model

# ──────────────────────────────────────────────
# EVALUATION
# ──────────────────────────────────────────────
def evaluate_model(model, dataset, split_name):
    """
    Evaluate model on a dataset split.
    Returns metrics dict and per-object predictions DataFrame.
    """
    model.eval()
    all_preds   = []
    all_labels  = []
    all_ids     = []
    all_subcats = []
    all_nviews  = []

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    with torch.no_grad():
        for embeddings, labels in loader:
            embeddings = embeddings.to(DEVICE)
            logits     = model(embeddings)
            preds      = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    for item in dataset.data:
        all_ids.append(item["object_id"])
        all_subcats.append(item["subcategory"])
        all_nviews.append(item["n_views"])

    acc    = accuracy_score(all_labels, all_preds)
    prec   = precision_score(all_labels, all_preds,
                             average="macro", zero_division=0)
    rec    = recall_score(all_labels, all_preds,
                          average="macro", zero_division=0)
    f1     = f1_score(all_labels, all_preds,
                      average="macro", zero_division=0)
    cm     = confusion_matrix(all_labels, all_preds,
                              labels=list(range(NUM_CLASSES)))
    report = classification_report(
        all_labels, all_preds,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    metrics = {
        "split"           : split_name,
        "accuracy"        : acc,
        "precision"       : prec,
        "recall"          : rec,
        "f1"              : f1,
        "confusion_matrix": cm,
        "report"          : report,
    }

    predictions = pd.DataFrame({
        "object_id"      : all_ids,
        "subcategory"    : all_subcats,
        "n_views"        : all_nviews,
        "true_label_idx" : all_labels,
        "pred_label_idx" : all_preds,
        "true_label_name": [CLASS_NAMES[l] for l in all_labels],
        "pred_label_name": [CLASS_NAMES[p] for p in all_preds],
        "correct"        : [t == p for t, p in zip(all_labels, all_preds)],
    })

    return metrics, predictions

def print_metrics(metrics, model_name):
    """Pretty print metrics for one model and split."""
    print(f"\n  -- {model_name} | {metrics['split']} split --")
    print(f"  Accuracy  (overall) : {metrics['accuracy']:.4f}")
    print(f"  Precision (macro)   : {metrics['precision']:.4f}")
    print(f"  Recall    (macro)   : {metrics['recall']:.4f}")
    print(f"  F1 Score  (macro)   : {metrics['f1']:.4f}")
    print(f"\n  Per-class report:")
    for line in metrics["report"].split("\n"):
        print(f"    {line}")
    cm = metrics["confusion_matrix"]
    print(f"  Confusion Matrix (rows=actual, cols=predicted):")
    header = f"  {'':>14}" + "".join(f"{n:>14}" for n in CLASS_NAMES)
    print(header)
    for i, row in enumerate(cm):
        row_str = f"  {CLASS_NAMES[i]:>14}" + "".join(f"{v:>14}" for v in row)
        print(row_str)

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load metadata
    with open(METADATA_PATH) as f:
        metadata = json.load(f)

    train_records = [r for r in metadata if r["split"] == "train"]
    val_records   = [r for r in metadata if r["split"] == "val"]
    test_records  = [r for r in metadata if r["split"] == "test"]

    print(f"[INFO] Train: {len(train_records)} | "
          f"Val: {len(val_records)} | Test: {len(test_records)}")

    # 2. Build MV datasets
    print("\n[INFO] Building Multi-View datasets (averaging all views per object)...")
    print("  Train:")
    train_ds = MVEmbeddingDataset(train_records, EMBEDDINGS_ROOT)
    print("  Val:")
    val_ds   = MVEmbeddingDataset(val_records,   EMBEDDINGS_ROOT)
    print("  Test:")
    test_ds  = MVEmbeddingDataset(test_records,  EMBEDDINGS_ROOT)

    # Print class distribution per split
    for name, ds in [("Train", train_ds), ("Val", val_ds), ("Test", test_ds)]:
        counts = Counter(item["label"] for item in ds.data)
        total  = len(ds.data)
        print(f"\n  {name} class distribution ({total} objects):")
        for idx, cname in enumerate(CLASS_NAMES):
            count = counts.get(idx, 0)
            pct   = 100 * count / total if total > 0 else 0
            print(f"    {cname:<14}: {count:>4}  ({pct:.1f}%)")

    # 3. Build dataloaders
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)

    # 4. Train both models
    linear_model = LinearClassifier(input_dim=EMBEDDING_DIM,
                                    num_classes=NUM_CLASSES)
    mlp_model    = MLPClassifier(input_dim=EMBEDDING_DIM,
                                 num_classes=NUM_CLASSES,
                                 dropout=DROPOUT)

    linear_model = train_model(linear_model, train_loader,
                               val_loader, "Linear (MV)")
    mlp_model    = train_model(mlp_model,    train_loader,
                               val_loader, "MLP (MV)")

    # 5. Evaluate on train and test
    print("\n" + "=" * 65)
    print("  EVALUATION RESULTS — MV STRATEGY (5-class)")
    print("=" * 65)

    linear_train_m, linear_train_preds = evaluate_model(
        linear_model, train_ds, "train")
    linear_test_m,  linear_test_preds  = evaluate_model(
        linear_model, test_ds,  "test")
    mlp_train_m,    mlp_train_preds    = evaluate_model(
        mlp_model, train_ds, "train")
    mlp_test_m,     mlp_test_preds     = evaluate_model(
        mlp_model, test_ds,  "test")

    print_metrics(linear_train_m, "Linear")
    print_metrics(linear_test_m,  "Linear")
    print_metrics(mlp_train_m,    "MLP")
    print_metrics(mlp_test_m,     "MLP")

    # 6. Side by side comparison
    print("\n" + "=" * 65)
    print("  MODEL COMPARISON — TEST SET (MV Strategy, 5-class)")
    print("=" * 65)
    print(f"  {'Metric':<14} {'Linear':<12} {'MLP':<12}")
    print(f"  {'-'*40}")
    for metric in ["accuracy", "precision", "recall", "f1"]:
        lv     = linear_test_m[metric]
        mv     = mlp_test_m[metric]
        winner = "< Linear" if lv > mv else ("< MLP" if mv > lv else "tie")
        print(f"  {metric:<14} {lv:<12.4f} {mv:<12.4f} {winner}")

    # 7. Save predictions CSV
    linear_test_preds["model"] = "linear_mv"
    mlp_test_preds["model"]    = "mlp_mv"
    all_preds = pd.concat([linear_test_preds, mlp_test_preds], ignore_index=True)
    csv_path  = RESULTS_DIR / "mv_age_classification_results.csv"
    all_preds.to_csv(csv_path, index=False)
    print(f"\n[INFO] Predictions saved -> {csv_path}")

    # 8. Save summary
    summary_path = RESULTS_DIR / "mv_age_classification_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("AGE GROUP CLASSIFICATION SUMMARY — MV STRATEGY\n")
        f.write("Strategy: Average all view embeddings per object\n")
        f.write("Classes: day-old=0, 2W=1, 3W=2, 4W=3, non-ostracod=4\n")
        f.write("Metrics: macro-averaged Precision, Recall, F1\n")
        f.write("=" * 65 + "\n\n")
        for model_name, train_m, test_m in [
            ("Linear", linear_train_m, linear_test_m),
            ("MLP",    mlp_train_m,    mlp_test_m),
        ]:
            f.write(f"Model: {model_name}\n")
            f.write(f"  Train Accuracy  : {train_m['accuracy']:.4f}\n")
            f.write(f"  Test  Accuracy  : {test_m['accuracy']:.4f}\n")
            f.write(f"  Test  Precision : {test_m['precision']:.4f}\n")
            f.write(f"  Test  Recall    : {test_m['recall']:.4f}\n")
            f.write(f"  Test  F1        : {test_m['f1']:.4f}\n\n")
            f.write(f"  Per-class report (test):\n")
            f.write(test_m["report"] + "\n")
            cm = test_m["confusion_matrix"]
            f.write(f"  Confusion Matrix (test):\n")
            f.write(f"  {'':>14}" +
                    "".join(f"{n:>14}" for n in CLASS_NAMES) + "\n")
            for i, row in enumerate(cm):
                f.write(f"  {CLASS_NAMES[i]:>14}" +
                        "".join(f"{v:>14}" for v in row) + "\n")
            f.write("\n" + "=" * 65 + "\n\n")

    print(f"[INFO] Summary saved  -> {summary_path}")
    print("\n[DONE]")


if __name__ == "__main__":
    main()