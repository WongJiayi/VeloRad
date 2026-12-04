"""
eval_text_head_auc.py — Measure TextHead AUC on GT x0 vs generated x̂_1.

Evaluates three signals on n validation samples:
  q      = σ(bce_head(ct_emb))    — CT evidence          (AUC should be ~0.77)
  p_gt   = σ(TextHead(x0_gt))     — TextHead on GT x0    (AUC should be ~0.976)
  p_gen  = σ(TextHead(x̂_1))       — TextHead on ODE x̂_1  (this is the key question)

If p_gen AUC is low (~0.5), guidance is firing on noise.
If p_gen AUC is high (~0.8+), something else limits guidance.

Usage:
    cd /path/to/VeloRad/src
    python ../scripts/eval_text_head_auc.py --num_samples 300
"""

import argparse
import copy
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoTokenizer, T5Config
from sklearn.metrics import roc_auc_score

from configs.config import load_config_from_yaml, load_sampling_configs
from modules.model import ELF_models
from modules.ct_proj import CTConditionProjector
from modules.t5_encoder import get_encoder
from utils.ct_rate_dataset import CTRateDataset
from utils.sampling_utils import get_sampling_steps, _ode_step
from utils.generation_utils import _CTContextWrapper, restore_cond

DEFAULT_CKPT    = "/path/to/checkpoints/VeloRad_ckp_bce/checkpoint_25000"
DEFAULT_CONFIG  = os.path.join(REPO_ROOT, "src/configs/training_configs/train_ct2report_v2.yml")
DEFAULT_PARQUET = "/path/to/CT-RATE/patch_tokens/patch_token_index_valid.parquet"
DEFAULT_CSV     = "/path/to/CT-RATE/dataset/radiology_text_reports/validation_reports.csv"
DEFAULT_LABELS  = "/path/to/CT-RATE/dataset/multi_abnormality_labels/valid_predicted_labels.csv"
DEFAULT_HF      = os.path.join(REPO_ROOT, "hf_cache")
DEFAULT_SAMP    = os.path.join(REPO_ROOT, "src/configs/sampling_configs/cond_sampling_configs.yml")
DEFAULT_TH_CKPT = "/path/to/VeloRad/checkpoints/text_head.pt"

FINDING_CLASSES = [
    "Medical material", "Arterial wall calcification", "Cardiomegaly",
    "Pericardial effusion", "Coronary artery wall calcification", "Hiatal hernia",
    "Lymphadenopathy", "Emphysema", "Atelectasis", "Lung nodule", "Lung opacity",
    "Pulmonary fibrotic sequela", "Pleural effusion", "Mosaic attenuation pattern",
    "Peribronchial thickening", "Consolidation", "Bronchiectasis",
    "Interlobular septal thickening",
]

LATENT_STD = 0.1816


class BCEHead(nn.Module):
    def __init__(self, d_model=512, n_classes=18, n_heads=8):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, d_model))
        self.attn  = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.mlp   = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(0.0), nn.Linear(d_model, n_classes),
        )
    def forward(self, x):
        q = self.query.expand(x.shape[0], -1, -1)
        out, _ = self.attn(q, x, x)
        return self.mlp(out.squeeze(1))


class TextHead(nn.Module):
    def __init__(self, d_model=512, n_classes=18, n_heads=8):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, d_model))
        self.attn  = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.mlp   = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(0.1), nn.Linear(d_model, n_classes),
        )
    def forward(self, x):
        q = self.query.expand(x.shape[0], -1, -1)
        out, _ = self.attn(q, x, x)
        return self.mlp(out.squeeze(1))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",     default=DEFAULT_CKPT)
    p.add_argument("--config",         default=DEFAULT_CONFIG)
    p.add_argument("--parquet",        default=DEFAULT_PARQUET)
    p.add_argument("--report_csv",     default=DEFAULT_CSV)
    p.add_argument("--labels",         default=DEFAULT_LABELS)
    p.add_argument("--hf_cache",       default=DEFAULT_HF)
    p.add_argument("--samp_cfg",       default=DEFAULT_SAMP)
    p.add_argument("--text_head_ckpt", default=DEFAULT_TH_CKPT)
    p.add_argument("--num_samples",    type=int, default=300)
    p.add_argument("--batch_size",     type=int, default=16)
    p.add_argument("--device",         default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.environ["HF_HOME"] = args.hf_cache

    config = load_config_from_yaml(args.config)
    config.ct_preload_to_ram = False

    t5_cfg = T5Config.from_pretrained(config.encoder_model_name, cache_dir=args.hf_cache)
    encoder_d_model = t5_cfg.d_model
    tokenizer = AutoTokenizer.from_pretrained(config.encoder_model_name, cache_dir=args.hf_cache)

    # ── Dataset + labels ─────────────────────────────────────────────────────
    dataset = CTRateDataset(
        parquet_path=args.parquet, tokenizer=tokenizer,
        n_ct_tokens=config.ct_max_tokens, report_max_len=config.max_length,
        report_csv=args.report_csv,
    )
    parquet_df = pd.read_parquet(args.parquet)[["VolumeName"]].reset_index(drop=True)
    labels_df  = pd.read_csv(args.labels)
    gt_matrix  = parquet_df.merge(labels_df, on="VolumeName", how="left")[FINDING_CLASSES].values.astype(np.float32)

    # ── GT report texts (for x0 encoding) ────────────────────────────────────
    reports_df = pd.read_csv(args.report_csv).fillna("")
    vol2text   = dict(zip(reports_df["VolumeName"].astype(str), reports_df["Findings_EN"].astype(str)))

    # ── Frozen T5 encoder ────────────────────────────────────────────────────
    _, t5_encoder = get_encoder(config.encoder_model_name, torch.float32)
    t5_encoder = t5_encoder.to(device).eval()
    for p in t5_encoder.parameters():
        p.requires_grad_(False)
    print("T5 encoder loaded (frozen).")

    # ── ELF model + CT proj ───────────────────────────────────────────────────
    ckpt_file = os.path.join(args.checkpoint, "checkpoint.pt") if os.path.isdir(args.checkpoint) else args.checkpoint
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    print(f"Checkpoint step={ckpt.get('step','?')}")

    sampling_configs = load_sampling_configs(args.samp_cfg)
    sc = sampling_configs[0]
    num_steps    = sc.num_sampling_steps[0]
    sc_cfg_scale = float(sc.self_cond_cfg_scales[0])

    use_cross_attn = getattr(config, "ct_use_cross_attn", False)
    base_model = ELF_models[config.model](
        text_encoder_dim=encoder_d_model, max_length=config.max_length,
        attn_drop=config.attn_dropout, proj_drop=config.proj_dropout,
        num_time_tokens=config.num_time_tokens,
        num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens,
        vocab_size=len(tokenizer),
        num_model_mode_tokens=config.num_model_mode_tokens,
        bottleneck_dim=config.bottleneck_dim, gradient_checkpointing=False,
        ct_context_dim=encoder_d_model if use_cross_attn else None,
    ).to(device)
    base_model.load_state_dict(ckpt["params"])
    eval_model = copy.deepcopy(base_model)
    eval_model.load_state_dict(ckpt.get("ema_params1", ckpt["params"]))
    eval_model.eval()

    ct_proj = CTConditionProjector(
        ct_dim=config.ct_dim, out_dim=encoder_d_model,
        max_tokens=config.ct_max_tokens,
        use_perceiver=getattr(config, "ct_use_perceiver", True),
        perceiver_heads=getattr(config, "ct_perceiver_heads", 8),
    ).to(device)
    ct_proj.load_state_dict(ckpt["ct_proj"])
    ct_proj.eval()

    # ── BCEHead (q) + TextHead (p) ────────────────────────────────────────────
    bce_head = BCEHead(d_model=encoder_d_model, n_classes=18).to(device).eval()
    bce_head.load_state_dict(ckpt["bce_head"])

    text_head = TextHead(d_model=encoder_d_model, n_classes=18).to(device).eval()
    th_ckpt   = torch.load(args.text_head_ckpt, map_location="cpu", weights_only=False)
    text_head.load_state_dict(th_ckpt["state_dict"])
    print(f"TextHead loaded (epoch={th_ckpt.get('epoch','?')}, val_auc={th_ckpt.get('val_auc',float('nan')):.4f})")

    param_dtype = next(eval_model.parameters()).dtype
    g_rng = torch.Generator(device="cpu").manual_seed(config.seed)
    n_samples = min(args.num_samples, len(dataset))
    print(f"\nEvaluating on {n_samples} samples …\n")

    all_q, all_p_gt, all_p_gen, all_gt = [], [], [], []

    for batch_start in tqdm(range(0, n_samples, args.batch_size), desc="TextHead AUC"):
        batch_idx = list(range(batch_start, min(batch_start + args.batch_size, n_samples)))

        # ── CT latents ───────────────────────────────────────────────────────
        samples    = [dataset[i] for i in batch_idx]
        ct_latents = [s["ct_latent"] for s in samples]
        vol_names  = [parquet_df.iloc[i]["VolumeName"] for i in batch_idx]

        max_ct = max(x.shape[0] for x in ct_latents)
        ct_arr = np.zeros((len(batch_idx), max_ct, ct_latents[0].shape[1]), dtype=np.float32)
        for i, ct in enumerate(ct_latents):
            ct_arr[i, :ct.shape[0]] = ct
        ct_latent_t = torch.from_numpy(ct_arr).to(device, dtype=param_dtype)

        # ── GT x0 via T5 ─────────────────────────────────────────────────────
        texts = [vol2text.get(str(v), "") for v in vol_names]
        tok_out = tokenizer(
            texts, max_length=256, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        ids  = tok_out["input_ids"].to(device)
        mask = tok_out["attention_mask"].to(device)

        use_bf16 = bool(getattr(config, "use_bf16", True)) and device.type == "cuda"
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ct_emb = ct_proj(ct_latent_t).to(param_dtype)

            # q: bce_head on CT
            q = torch.sigmoid(bce_head(ct_emb.float())).float().cpu().numpy()

            # p_gt: TextHead on GT x0
            x0_gt = t5_encoder(input_ids=ids, attention_mask=mask) / LATENT_STD
            p_gt  = torch.sigmoid(text_head(x0_gt.float())).float().cpu().numpy()

            # p_gen: TextHead on generated x̂_1 (full ODE)
            t_steps = get_sampling_steps(
                n_steps=num_steps, time_schedule=sc.time_schedule,
                P_mean=config.denoiser_p_mean, P_std=config.denoiser_p_std,
                device=device, dtype=param_dtype,
            )
            bsz = len(batch_idx)
            cond_seq      = torch.zeros((bsz, config.max_length, encoder_d_model), dtype=param_dtype, device=device)
            cond_seq_mask = torch.zeros(bsz, config.max_length, dtype=param_dtype, device=device)
            z = (torch.randn((bsz, config.max_length, encoder_d_model),
                              generator=g_rng, dtype=param_dtype) * config.denoiser_noise_scale).to(device)

            active_model = _CTContextWrapper(eval_model, ct_emb)
            x_pred = restore_cond(torch.zeros_like(z), cond_seq, cond_seq_mask)
            step_kwargs = dict(
                model=active_model, config=config,
                cfg_scale=1.0, self_cond_cfg_scale=sc_cfg_scale,
                cond_seq=cond_seq, cond_seq_mask=cond_seq_mask,
            )
            for i in range(len(t_steps) - 1):
                z, x_pred = _ode_step(
                    z=z, t=t_steps[i].item(), t_next=t_steps[i+1].item(),
                    x_pred_prev=x_pred, **step_kwargs,
                )
            p_gen = torch.sigmoid(text_head(z.float())).float().cpu().numpy()

        all_q.append(q)
        all_p_gt.append(p_gt)
        all_p_gen.append(p_gen)
        all_gt.append(gt_matrix[batch_idx])

    all_q     = np.concatenate(all_q)
    all_p_gt  = np.concatenate(all_p_gt)
    all_p_gen = np.concatenate(all_p_gen)
    all_gt    = np.concatenate(all_gt)

    # ── Per-class AUC ─────────────────────────────────────────────────────────
    print(f"\n{'Finding':<42} {'AUC(q=CT)':>10} {'AUC(p_gt)':>10} {'AUC(p_gen)':>10}  support")
    print("-" * 80)
    aucs_q, aucs_gt, aucs_gen = [], [], []
    for i, cls in enumerate(FINDING_CLASSES):
        gt_i = all_gt[:, i]
        if gt_i.sum() < 2 or (1 - gt_i).sum() < 2:
            continue
        aq  = roc_auc_score(gt_i, all_q[:, i])
        agt = roc_auc_score(gt_i, all_p_gt[:, i])
        agn = roc_auc_score(gt_i, all_p_gen[:, i])
        aucs_q.append(aq); aucs_gt.append(agt); aucs_gen.append(agn)
        print(f"{cls:<42} {aq:10.4f} {agt:10.4f} {agn:10.4f}  {int(gt_i.sum())}")
    print("-" * 80)
    print(f"{'Macro avg':<42} {np.mean(aucs_q):10.4f} {np.mean(aucs_gt):10.4f} {np.mean(aucs_gen):10.4f}")
    print(f"\nKey: AUC(p_gt)={np.mean(aucs_gt):.4f} (GT latents, in-distribution)")
    print(f"     AUC(p_gen)={np.mean(aucs_gen):.4f} (generated x̂_1, OUT-of-distribution)")
    print(f"     Transfer loss = {np.mean(aucs_gt)-np.mean(aucs_gen):.4f}")


if __name__ == "__main__":
    main()
