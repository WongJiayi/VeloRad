"""
train_text_head.py — Train a text-latent binary finding classifier (TextHead).

  x0 = T5Encoder(report) / latent_std   (matches ELF's training x0)
  TextHead: cross-attn pooler (same arch as BCEHead) → 18 binary findings

After training, p = σ(text_head(x̂_1)) gives a valid guidance signal for f_φ.

Usage:
    cd /path/to/VeloRad/src
    python ../scripts/train_text_head.py --epochs 20 --device cuda:0
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer
from sklearn.metrics import roc_auc_score

from modules.t5_encoder import get_encoder

BASE_DIR     = "/path/to"
CKPT_DIR     = os.path.join(BASE_DIR, "VeloRad/checkpoints")
HF_CACHE     = os.path.join(BASE_DIR, "VeloRad/hf_cache")

DEFAULT_TRAIN_REPORTS = os.path.join(BASE_DIR, "train_reports.csv")
DEFAULT_TRAIN_LABELS  = os.path.join(BASE_DIR, "train_predicted_labels.csv")
DEFAULT_VALID_REPORTS = os.path.join(BASE_DIR, "validation_reports.csv")
DEFAULT_VALID_LABELS  = os.path.join(BASE_DIR, "valid_predicted_labels.csv")

ENCODER_MODEL = "t5-small"
LATENT_STD    = 0.1816
MAX_LENGTH    = 256

FINDING_CLASSES = [
    "Medical material", "Arterial wall calcification", "Cardiomegaly",
    "Pericardial effusion", "Coronary artery wall calcification", "Hiatal hernia",
    "Lymphadenopathy", "Emphysema", "Atelectasis", "Lung nodule", "Lung opacity",
    "Pulmonary fibrotic sequela", "Pleural effusion", "Mosaic attenuation pattern",
    "Peribronchial thickening", "Consolidation", "Bronchiectasis",
    "Interlobular septal thickening",
]


class TextLabelDataset(Dataset):
    def __init__(self, reports_csv, labels_csv, tokenizer, max_length=MAX_LENGTH):
        reports_df = pd.read_csv(reports_csv)
        labels_df  = pd.read_csv(labels_csv)
        merged = reports_df.merge(labels_df, on="VolumeName", how="inner")
        merged["text"] = merged["Findings_EN"].fillna("").astype(str).str.strip()
        merged = merged[~merged["text"].str.lower().isin(["", "nan", "not given"])]
        self.texts     = merged["text"].tolist()
        self.labels    = merged[FINDING_CLASSES].values.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length
        print(f"  Dataset: {len(self.texts)} samples")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.from_numpy(self.labels[idx]),
        }


class TextHead(nn.Module):
    """Cross-attention pooler: (B, L, d) → (B, n_classes). Same arch as BCEHead."""
    def __init__(self, d_model=512, n_classes=18, n_heads=8):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, d_model))
        self.attn  = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.mlp   = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(0.1), nn.Linear(d_model, n_classes),
        )
        nn.init.normal_(self.query, std=0.02)

    def forward(self, x):
        q = self.query.expand(x.shape[0], -1, -1)
        out, _ = self.attn(q, x, x)
        return self.mlp(out.squeeze(1))


def eval_auc(model, loader, encoder, device):
    model.eval()
    all_probs, all_gt = [], []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            gt   = batch["labels"].numpy()
            x0 = encoder(input_ids=ids, attention_mask=mask) / LATENT_STD
            logits = model(x0.float())
            probs = torch.sigmoid(logits).float().cpu().numpy()
            all_probs.append(probs)
            all_gt.append(gt)
    all_probs = np.concatenate(all_probs)
    all_gt    = np.concatenate(all_gt)
    aucs = []
    for i in range(len(FINDING_CLASSES)):
        gt_i = all_gt[:, i]
        if gt_i.sum() >= 2 and (1 - gt_i).sum() >= 2:
            aucs.append(roc_auc_score(gt_i, all_probs[:, i]))
    return np.mean(aucs), all_probs, all_gt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_reports", default=DEFAULT_TRAIN_REPORTS)
    p.add_argument("--train_labels",  default=DEFAULT_TRAIN_LABELS)
    p.add_argument("--valid_reports", default=DEFAULT_VALID_REPORTS)
    p.add_argument("--valid_labels",  default=DEFAULT_VALID_LABELS)
    p.add_argument("--epochs",        type=int, default=20)
    p.add_argument("--batch_size",    type=int, default=64)
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--device",        default="cuda:0")
    p.add_argument("--out",           default=os.path.join(CKPT_DIR, "text_head.pt"))
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.environ["HF_HOME"] = HF_CACHE

    # ── Tokenizer + Encoder ──────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_MODEL, cache_dir=HF_CACHE)
    _, encoder = get_encoder(ENCODER_MODEL, torch.float32)
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    print(f"T5-small encoder loaded (frozen).")

    # ── Datasets ─────────────────────────────────────────────────────────────
    print("Train:")
    train_ds = TextLabelDataset(args.train_reports, args.train_labels, tokenizer)
    print("Valid:")
    valid_ds = TextLabelDataset(args.valid_reports, args.valid_labels, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    model     = TextHead(d_model=512, n_classes=18).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(train_loader)
    )

    best_auc  = 0.0
    print(f"\nTraining TextHead for {args.epochs} epochs …\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.no_grad():
                x0 = encoder(input_ids=ids, attention_mask=mask) / LATENT_STD

            logits = model(x0.float())
            loss   = criterion(logits.float(), labels)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_auc, _, _ = eval_auc(model, valid_loader, encoder, device)
        print(f"Epoch {epoch:2d}  loss={avg_loss:.4f}  val_macro_AUC={val_auc:.4f}"
              + (" ← best" if val_auc > best_auc else ""))

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "val_auc": val_auc}, args.out)

    print(f"\nBest val_macro_AUC = {best_auc:.4f}")
    print(f"Saved → {args.out}")

    # ── Per-class AUC on best ckpt ────────────────────────────────────────────
    ckpt = torch.load(args.out, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    _, probs, gt = eval_auc(model, valid_loader, encoder, device)
    print(f"\n{'Finding':40s}  {'AUC':>8}  {'support':>8}")
    print("-" * 60)
    for i, cls in enumerate(FINDING_CLASSES):
        gt_i = gt[:, i]
        if gt_i.sum() >= 2 and (1 - gt_i).sum() >= 2:
            auc = roc_auc_score(gt_i, probs[:, i])
            print(f"{cls:40s}  {auc:8.4f}  {int(gt_i.sum()):>8}")
    print("-" * 60)


if __name__ == "__main__":
    main()
