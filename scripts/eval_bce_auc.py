"""
eval_bce_auc.py — Per-class AUC of bce_head applied to ODE output latents.

Evaluates two signals:
  q = σ(bce_head(ct_emb))   : CT evidence (from CT patch tokens)
  p = σ(bce_head(x̂_1))      : text prediction (from final ODE latent z)

Usage:
    cd /path/to/VeloRad/src
    python ../scripts/eval_bce_auc.py --num_samples 300
"""

import argparse
import copy
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, T5Config
from sklearn.metrics import roc_auc_score

from configs.config import load_config_from_yaml, load_sampling_configs
from modules.model import ELF_models
from modules.ct_proj import CTConditionProjector
from utils.ct_rate_dataset import CTRateDataset
from utils.sampling_utils import get_sampling_steps, _ode_step, restore_cond
from utils.generation_utils import _CTContextWrapper

DEFAULT_CKPT    = "/path/to/checkpoints/VeloRad_ckp_bce/checkpoint_25000"
DEFAULT_CONFIG  = os.path.join(REPO_ROOT, "src/configs/training_configs/train_ct2report_v2.yml")
DEFAULT_PARQUET = "/path/to/CT-RATE/patch_tokens/patch_token_index_valid.parquet"
DEFAULT_CSV     = "/path/to/CT-RATE/dataset/radiology_text_reports/validation_reports.csv"
DEFAULT_LABELS  = "/path/to/CT-RATE/dataset/multi_abnormality_labels/valid_predicted_labels.csv"
DEFAULT_HF      = os.path.join(REPO_ROOT, "hf_cache")
DEFAULT_SAMP    = os.path.join(REPO_ROOT, "src/configs/sampling_configs/cond_sampling_configs.yml")

FINDING_CLASSES = [
    "Medical material", "Arterial wall calcification", "Cardiomegaly",
    "Pericardial effusion", "Coronary artery wall calcification", "Hiatal hernia",
    "Lymphadenopathy", "Emphysema", "Atelectasis", "Lung nodule", "Lung opacity",
    "Pulmonary fibrotic sequela", "Pleural effusion", "Mosaic attenuation pattern",
    "Peribronchial thickening", "Consolidation", "Bronchiectasis",
    "Interlobular septal thickening",
]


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
        B = x.shape[0]
        q = self.query.expand(B, -1, -1)
        out, _ = self.attn(q, x, x)
        return self.mlp(out.squeeze(1))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  default=DEFAULT_CKPT)
    p.add_argument("--config",      default=DEFAULT_CONFIG)
    p.add_argument("--parquet",     default=DEFAULT_PARQUET)
    p.add_argument("--report_csv",  default=DEFAULT_CSV)
    p.add_argument("--labels",      default=DEFAULT_LABELS)
    p.add_argument("--hf_cache",    default=DEFAULT_HF)
    p.add_argument("--samp_cfg",    default=DEFAULT_SAMP)
    p.add_argument("--num_samples", type=int, default=300)
    p.add_argument("--batch_size",  type=int, default=16)
    p.add_argument("--device",      default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    # ── Config / tokenizer ────────────────────────────────────────────────────
    config = load_config_from_yaml(args.config)
    config.ct_preload_to_ram = False
    os.environ["HF_HOME"] = args.hf_cache
    t5_cfg = T5Config.from_pretrained(config.encoder_model_name, cache_dir=args.hf_cache)
    encoder_d_model = t5_cfg.d_model
    tokenizer = AutoTokenizer.from_pretrained(config.encoder_model_name, cache_dir=args.hf_cache)

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = CTRateDataset(
        parquet_path=args.parquet, tokenizer=tokenizer,
        n_ct_tokens=config.ct_max_tokens, report_max_len=config.max_length,
        report_csv=args.report_csv,
    )

    # Load GT labels, aligned to dataset order via parquet
    parquet = pd.read_parquet(args.parquet)[["VolumeName"]].reset_index(drop=True)
    labels_df = pd.read_csv(args.labels)
    merged = parquet.merge(labels_df, on="VolumeName", how="left")
    gt_matrix = merged[FINDING_CLASSES].values.astype(np.float32)  # (3039, 18)

    n_samples = min(args.num_samples, len(dataset))
    print(f"Evaluating bce_head AUC on {n_samples} samples")

    # ── Checkpoint ────────────────────────────────────────────────────────────
    ckpt_file = os.path.join(args.checkpoint, "checkpoint.pt") if os.path.isdir(args.checkpoint) else args.checkpoint
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    print(f"  step={ckpt.get('step','?')}")

    # ── Model ─────────────────────────────────────────────────────────────────
    sampling_configs = load_sampling_configs(args.samp_cfg)
    sc = sampling_configs[0]
    num_steps    = sc.num_sampling_steps[0]
    sc_cfg_scale = float(sc.self_cond_cfg_scales[0])

    use_cross_attn = getattr(config, "ct_use_cross_attn", False)
    vocab_size     = len(tokenizer)
    base_model = ELF_models[config.model](
        text_encoder_dim=encoder_d_model, max_length=config.max_length,
        attn_drop=config.attn_dropout, proj_drop=config.proj_dropout,
        num_time_tokens=config.num_time_tokens,
        num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens,
        vocab_size=vocab_size,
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

    bce_head = BCEHead(d_model=encoder_d_model, n_classes=18).to(device).eval()
    bce_head.load_state_dict(ckpt["bce_head"])
    print("  bce_head loaded.")

    param_dtype = next(eval_model.parameters()).dtype
    g_rng = torch.Generator(device="cpu").manual_seed(config.seed)

    # ── Collect predictions ───────────────────────────────────────────────────
    all_q, all_p, all_gt = [], [], []

    for batch_start in tqdm(range(0, n_samples, args.batch_size), desc="bce_head AUC"):
        batch_idx = list(range(batch_start, min(batch_start + args.batch_size, n_samples)))

        ct_latents = []
        for idx in batch_idx:
            ct_latents.append(dataset[idx]["ct_latent"])

        max_ct = max(x.shape[0] for x in ct_latents)
        ct_arr = np.zeros((len(batch_idx), max_ct, ct_latents[0].shape[1]), dtype=np.float32)
        for i, ct in enumerate(ct_latents):
            ct_arr[i, :ct.shape[0]] = ct
        ct_latent_t = torch.from_numpy(ct_arr).to(device, dtype=param_dtype)

        use_bf16 = bool(getattr(config, "use_bf16", True)) and device.type == "cuda"
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ct_emb = ct_proj(ct_latent_t).to(param_dtype)

            # q from CT
            q = torch.sigmoid(bce_head(ct_emb.float())).float().cpu().numpy()

            # Run ODE to get x̂_1
            t_steps = get_sampling_steps(
                n_steps=num_steps, time_schedule=sc.time_schedule,
                P_mean=config.denoiser_p_mean, P_std=config.denoiser_p_std,
                device=device, dtype=param_dtype,
            )
            bsz = len(batch_idx)
            cond_seq = torch.zeros((bsz, config.max_length, encoder_d_model), dtype=param_dtype, device=device)
            cond_seq_mask = torch.zeros(bsz, config.max_length, dtype=param_dtype, device=device)
            z = (torch.randn((bsz, config.max_length, encoder_d_model),
                              generator=g_rng, dtype=param_dtype)
                 * config.denoiser_noise_scale).to(device)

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

            # p from x̂_1 (final ODE latent)
            p = torch.sigmoid(bce_head(z.float())).float().cpu().numpy()

        gt = gt_matrix[batch_idx]  # (B, 18)
        all_q.append(q)
        all_p.append(p)
        all_gt.append(gt)

    all_q  = np.concatenate(all_q,  axis=0)  # (N, 18)
    all_p  = np.concatenate(all_p,  axis=0)
    all_gt = np.concatenate(all_gt, axis=0)

    # ── Per-class AUC ─────────────────────────────────────────────────────────
    print(f"\n{'Finding':40s}  {'AUC(q=CT)':>10}  {'AUC(p=x̂_1)':>10}  {'support':>8}")
    print("-" * 75)
    auc_q_list, auc_p_list = [], []
    for i, cls in enumerate(FINDING_CLASSES):
        gt_i = all_gt[:, i]
        if gt_i.sum() < 2 or (1 - gt_i).sum() < 2:
            print(f"{cls:40s}  {'skip':>10}  {'skip':>10}  {int(gt_i.sum()):>8}")
            continue
        auc_q = roc_auc_score(gt_i, all_q[:, i])
        auc_p = roc_auc_score(gt_i, all_p[:, i])
        auc_q_list.append(auc_q)
        auc_p_list.append(auc_p)
        print(f"{cls:40s}  {auc_q:10.4f}  {auc_p:10.4f}  {int(gt_i.sum()):>8}")

    print("-" * 75)
    print(f"{'Macro average':40s}  {np.mean(auc_q_list):10.4f}  {np.mean(auc_p_list):10.4f}")
    print(f"\n  AUC(q=CT emb):   {np.mean(auc_q_list):.4f}  ← how much CT signal bce_head captures")
    print(f"  AUC(p=x̂_1):      {np.mean(auc_p_list):.4f}  ← how much finding info is in generated latent")


if __name__ == "__main__":
    main()
