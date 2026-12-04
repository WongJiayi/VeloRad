"""
evaluate.py — CT2Report evaluation pipeline.

Inputs:
  --gen         JSONL with {"id": int, "volume_name": str, "generated": str}
  --out         output directory (default: eval_results/)

Computes:
  A. Clinical: RadBERT 18-class macro/micro F1 + per-class F1
  B. NLG: BLEU-1/4, ROUGE-1/2/L, METEOR
  C. Stratified clinical F1 by abnormality count (common/moderate/dense)

Fixed paths (edit as needed):
  GT labels  : valid_predicted_labels.csv
  GT reports : validation_reports.csv
  Parquet    : patch_token_index_valid.parquet  (gives VolumeName order)
  RadBERT    : hf_cache/RadBertClassifier.pth
  RadBERT HF : StanfordAIMI/RadBERT

Usage:
    cd /path/to/VeloRad
    python scripts/evaluate.py --gen eval_results/full_val_generated.jsonl
"""

import argparse
import csv
import json
import os
import re
import sys
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Fixed dataset paths ───────────────────────────────────────────────────────
GT_LABELS_CSV  = "/path/to/CT-RATE/dataset/multi_abnormality_labels/valid_predicted_labels.csv"
GT_REPORTS_CSV = "/path/to/CT-RATE/dataset/radiology_text_reports/validation_reports.csv"
VALID_PARQUET  = "/path/to/CT-RATE/patch_tokens/patch_token_index_valid.parquet"
RADBERT_CKP    = os.path.join(REPO_ROOT, "hf_cache/RadBertClassifier.pth")
HF_CACHE       = os.path.join(REPO_ROOT, "hf_cache")

RADBERT_CLASSES = [
    "Medical material", "Arterial wall calcification", "Cardiomegaly",
    "Pericardial effusion", "Coronary artery wall calcification", "Hiatal hernia",
    "Lymphadenopathy", "Emphysema", "Atelectasis", "Lung nodule", "Lung opacity",
    "Pulmonary fibrotic sequela", "Pleural effusion", "Mosaic attenuation pattern",
    "Peribronchial thickening", "Consolidation", "Bronchiectasis",
    "Interlobular septal thickening",
]
N_CLASSES = len(RADBERT_CLASSES)  # 18


# ═══════════════════════════════════════════════════════════════════════════════
# 0. Text normalisation
# ═══════════════════════════════════════════════════════════════════════════════
def normalize(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


# ═══════════════════════════════════════════════════════════════════════════════
# A. RadBERT 18-class labeler
# ═══════════════════════════════════════════════════════════════════════════════
def build_radbert(hf_cache: str, ckp_path: str, device):
    """Load RadBERT classifier (StanfordAIMI/RadBERT + Linear(768,18))."""
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, RobertaConfig, RobertaModel

    os.environ["HF_HOME"] = hf_cache

    # Use roberta-base tokenizer — vocab_size=50265 matches the .pth weights.
    # StanfordAIMI/RadBERT's own tokenizer is BERT-style (28996 tokens) and does NOT match.
    print("Loading RadBERT tokenizer (roberta-base) + hardcoded config ...")
    tokenizer = AutoTokenizer.from_pretrained("roberta-base", cache_dir=hf_cache)
    config    = RobertaConfig(
        vocab_size=50265, hidden_size=768, num_hidden_layers=12,
        num_attention_heads=12, intermediate_size=3072,
        max_position_embeddings=514, type_vocab_size=1,
    )

    class _Classifier(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.model      = RobertaModel(cfg)
            self.classifier = nn.Linear(cfg.hidden_size, N_CLASSES)

        def forward(self, input_ids, attention_mask):
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            return self.classifier(out.pooler_output)

    print(f"Loading weights from {ckp_path} ...")
    clf = _Classifier(config)
    sd  = torch.load(ckp_path, map_location="cpu", weights_only=False)
    # strict=False: ignores legacy 'model.embeddings.position_ids' buffer
    clf.load_state_dict(sd, strict=False)
    clf = clf.to(device).eval()
    return tokenizer, clf


@torch.no_grad()
def radbert_infer(texts, tokenizer, model, device, batch_size: int = 32, threshold: float = 0.5):
    """texts: list[str] → np.ndarray of shape (N, 18) with 0/1 labels."""
    import numpy as np
    import torch

    all_preds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc   = tokenizer(
            batch, padding=True, truncation=True,
            max_length=512, return_tensors="pt",
        )
        input_ids      = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        logits = model(input_ids, attention_mask)          # (B, 18)
        probs  = torch.sigmoid(logits).cpu().numpy()
        preds  = (probs >= threshold).astype(int)
        all_preds.append(preds)
    return np.vstack(all_preds)  # (N, 18)


# ═══════════════════════════════════════════════════════════════════════════════
# A2. Clinical metrics
# ═══════════════════════════════════════════════════════════════════════════════
def clinical_metrics(y_pred, y_gt):
    """y_pred, y_gt: np.ndarray (N, 18)."""
    import numpy as np
    from sklearn.metrics import precision_recall_fscore_support, f1_score

    p, r, f, sup = precision_recall_fscore_support(
        y_gt, y_pred, average=None, zero_division=0, labels=list(range(N_CLASSES))
    )
    macro_f1    = f1_score(y_gt, y_pred, average="macro",    zero_division=0)
    micro_f1    = f1_score(y_gt, y_pred, average="micro",    zero_division=0)
    weighted_f1 = f1_score(y_gt, y_pred, average="weighted", zero_division=0)
    macro_p  = float(np.mean(p))
    macro_r  = float(np.mean(r))

    wp, wr, wf, _ = precision_recall_fscore_support(
        y_gt, y_pred, average="weighted", zero_division=0
    )
    weighted_p = float(wp)
    weighted_r = float(wr)

    per_class = [
        {
            "class_name": RADBERT_CLASSES[k],
            "precision":  float(p[k]),
            "recall":     float(r[k]),
            "f1":         float(f[k]),
            "support":    int(sup[k]),
        }
        for k in range(N_CLASSES)
    ]
    return {
        "macro_f1":    float(macro_f1),
        "micro_f1":    float(micro_f1),
        "macro_p":     macro_p,
        "macro_r":     macro_r,
        "weighted_f1": float(weighted_f1),
        "weighted_p":  weighted_p,
        "weighted_r":  weighted_r,
    }, per_class


# ═══════════════════════════════════════════════════════════════════════════════
# B. NLG metrics
# ═══════════════════════════════════════════════════════════════════════════════
def nlg_metrics(hypotheses, references):
    """hypotheses, references: list[str] (already normalised)."""
    import sacrebleu
    from sacrebleu.metrics import BLEU
    from rouge_score import rouge_scorer

    bleu_scores = {}
    for n in (1, 2, 3, 4):
        scorer = BLEU(max_ngram_order=n, lowercase=True, effective_order=True)
        bleu_scores[n] = scorer.corpus_score(hypotheses, [references]).score

    bl_mean = sum(bleu_scores[n] for n in (1, 2, 3, 4)) / 4.0

    rscorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1s, r2s, rLs = [], [], []
    for hyp, ref in zip(hypotheses, references):
        s = rscorer.score(ref, hyp)
        r1s.append(s["rouge1"].fmeasure * 100)
        r2s.append(s["rouge2"].fmeasure * 100)
        rLs.append(s["rougeL"].fmeasure * 100)

    meteor = None
    try:
        import nltk
        _nltk_dir = "~/nltk_data"
        os.makedirs(_nltk_dir, exist_ok=True)
        if _nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, _nltk_dir)
        for _pkg in ("wordnet", "omw-1.4", "punkt", "punkt_tab"):
            try:
                nltk.data.find(_pkg)
            except LookupError:
                nltk.download(_pkg, download_dir=_nltk_dir, quiet=True)
        from nltk.translate.meteor_score import meteor_score
        scores = [
            meteor_score([nltk.word_tokenize(ref)], nltk.word_tokenize(hyp))
            for hyp, ref in zip(hypotheses, references)
        ]
        meteor = float(sum(scores) / len(scores)) * 100
    except Exception as e:
        print(f"  [METEOR skipped: {e}]")

    return {
        "bleu1":   round(bleu_scores[1], 2),
        "bleu2":   round(bleu_scores[2], 2),
        "bleu3":   round(bleu_scores[3], 2),
        "bleu4":   round(bleu_scores[4], 2),
        "bl_mean": round(bl_mean, 2),
        "rouge1":  round(sum(r1s) / len(r1s), 2),
        "rouge2":  round(sum(r2s) / len(r2s), 2),
        "rougeL":  round(sum(rLs) / len(rLs), 2),
        "meteor":  round(meteor, 2) if meteor is not None else None,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# C. Stratified evaluation
# ═══════════════════════════════════════════════════════════════════════════════
def stratify(y_gt):
    """Return index buckets by abnormality count."""
    buckets = {"common": [], "moderate": [], "dense": []}
    for i, row in enumerate(y_gt):
        n = int(row.sum())
        if n <= 1:
            buckets["common"].append(i)
        elif n <= 4:
            buckets["moderate"].append(i)
        else:
            buckets["dense"].append(i)
    return buckets


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gen",        required=True, help="Generated JSONL")
    p.add_argument("--out",        default=os.path.join(REPO_ROOT, "eval_results"),
                   help="Output directory")
    p.add_argument("--gt_labels",  default=GT_LABELS_CSV)
    p.add_argument("--gt_reports", default=GT_REPORTS_CSV)
    p.add_argument("--parquet",    default=VALID_PARQUET)
    p.add_argument("--radbert_ckp", default=RADBERT_CKP)
    p.add_argument("--hf_cache",   default=HF_CACHE)
    p.add_argument("--device",     default="cuda:0")
    p.add_argument("--radbert_bs", type=int, default=32, help="RadBERT batch size")
    p.add_argument("--threshold",  type=float, default=0.5)
    p.add_argument("--skip_radbert", action="store_true",
                   help="Skip RadBERT (only compute NLG)")
    return p.parse_args()


def main():
    import numpy as np
    import pandas as pd
    import torch

    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load parquet to get VolumeName order ──────────────────────────────────
    print("Loading parquet (VolumeName order)...")
    df_par = pd.read_parquet(args.parquet)[["VolumeName"]].reset_index(drop=True)
    vol_order = list(df_par["VolumeName"])  # index i → VolumeName

    # ── Load GT labels (keyed by VolumeName) ──────────────────────────────────
    print("Loading GT labels...")
    df_lab = pd.read_csv(args.gt_labels)
    lab_by_vol = {}
    for _, row in df_lab.iterrows():
        lab_by_vol[row["VolumeName"]] = [int(row[c]) for c in RADBERT_CLASSES]

    # ── Load GT reports (keyed by VolumeName) ─────────────────────────────────
    print("Loading GT reports...")
    df_rep = pd.read_csv(args.gt_reports)
    rep_by_vol = {}
    for _, row in df_rep.iterrows():
        text = str(row.get("Findings_EN", "") or "").strip()
        rep_by_vol[row["VolumeName"]] = text

    # ── Load generated JSONL ──────────────────────────────────────────────────
    print(f"Loading generated JSONL: {args.gen}")
    gen_by_id = {}
    with open(args.gen) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            gen_by_id[int(d["id"])] = d.get("generated", "")

    ids_sorted = sorted(gen_by_id.keys())
    print(f"  {len(ids_sorted)} generated samples (ids {ids_sorted[0]}–{ids_sorted[-1]})")

    # ── Align: id → VolumeName → GT ───────────────────────────────────────────
    gen_texts, gt_texts, gt_labels_list, volume_names = [], [], [], []
    skipped = 0
    for idx in ids_sorted:
        if idx >= len(vol_order):
            skipped += 1
            continue
        vn = vol_order[idx]
        if vn not in lab_by_vol:
            skipped += 1
            continue
        gen_texts.append(normalize(gen_by_id[idx]))
        gt_texts.append(normalize(rep_by_vol.get(vn, "")))
        gt_labels_list.append(lab_by_vol[vn])
        volume_names.append(vn)

    if skipped:
        print(f"  Skipped {skipped} samples (no GT label / out of range)")
    N = len(gen_texts)
    print(f"  Aligned {N} samples")
    assert N > 0, "No aligned samples!"

    y_gt = np.array(gt_labels_list, dtype=np.int32)  # (N, 18)

    # ── A. RadBERT clinical metrics ───────────────────────────────────────────
    clin_results, per_class, strat_results = None, None, None

    if not args.skip_radbert:
        print("\n[A] RadBERT inference...")
        rb_tok, rb_model = build_radbert(args.hf_cache, args.radbert_ckp, device)
        y_pred = radbert_infer(gen_texts, rb_tok, rb_model, device,
                               batch_size=args.radbert_bs, threshold=args.threshold)
        clin_results, per_class = clinical_metrics(y_pred, y_gt)
        print(f"  macro F1 = {clin_results['macro_f1']:.4f}  "
              f"micro F1 = {clin_results['micro_f1']:.4f}  "
              f"P = {clin_results['macro_p']:.4f}  "
              f"R = {clin_results['macro_r']:.4f}")

        # Stratified
        buckets = stratify(y_gt)
        strat_results = {}
        for name, idxs in buckets.items():
            if not idxs:
                continue
            sub_pred = y_pred[idxs]
            sub_gt   = y_gt[idxs]
            c, _     = clinical_metrics(sub_pred, sub_gt)
            strat_results[name] = {**c, "n": len(idxs)}
            print(f"  [{name:8s}] n={len(idxs):4d}  macro_f1={c['macro_f1']:.4f}")
    else:
        print("[A] RadBERT skipped (--skip_radbert)")

    # ── B. NLG metrics ────────────────────────────────────────────────────────
    print("\n[B] NLG metrics...")
    nlg = nlg_metrics(gen_texts, gt_texts)
    print(f"  BLEU-1={nlg['bleu1']}  BLEU-4={nlg['bleu4']}  "
          f"ROUGE-L={nlg['rougeL']}  METEOR={nlg['meteor']}")

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "n_samples": N,
        "clinical":  clin_results,
        "stratified": strat_results,
        "nlg":        nlg,
    }
    out_json = os.path.join(args.out, "results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_json}")

    if per_class:
        out_csv = os.path.join(args.out, "per_class.csv")
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["class_name", "precision", "recall", "f1", "support"])
            w.writeheader()
            w.writerows(per_class)
        print(f"Saved: {out_csv}")

    if strat_results:
        out_strat = os.path.join(args.out, "stratified.json")
        with open(out_strat, "w") as f:
            json.dump(strat_results, f, indent=2)
        print(f"Saved: {out_strat}")

    # ── Pretty summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    if clin_results:
        print(f"Clinical  macro F1     : {clin_results['macro_f1']:.4f}  (SOTA range: 0.42–0.48)")
        print(f"          micro F1     : {clin_results['micro_f1']:.4f}")
        print(f"          macro P      : {clin_results['macro_p']:.4f}")
        print(f"          macro R      : {clin_results['macro_r']:.4f}")
        print(f"          weighted F1  : {clin_results['weighted_f1']:.4f}")
        print(f"          weighted P   : {clin_results['weighted_p']:.4f}")
        print(f"          weighted R   : {clin_results['weighted_r']:.4f}")
    print(f"NLG       BLEU-1   : {nlg['bleu1']}")
    print(f"          BLEU-2   : {nlg['bleu2']}")
    print(f"          BLEU-3   : {nlg['bleu3']}")
    print(f"          BLEU-4   : {nlg['bleu4']}")
    print(f"          BL-mean  : {nlg['bl_mean']}")
    print(f"          ROUGE-L  : {nlg['rougeL']}")
    print(f"          METEOR   : {nlg['meteor']}")
    print("=" * 60)


if __name__ == "__main__":
    import torch
    main()
