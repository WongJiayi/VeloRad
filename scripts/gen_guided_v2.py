"""
gen_guided_v2.py — Inference-time recall guidance with a proper text-latent classifier.

Fixes the null-result from gen_guided.py:
  gen_guided.py used bce_head(x̂_1) for p → AUC=0.49 (random, head trained on CT only)
  gen_guided_v2.py uses TextHead(x̂_1) for p → AUC=0.976 on GT latents

Algorithm (unchanged):
  q  = σ(bce_head(ct_emb))       # CT evidence (pre-computed once, AUC=0.77)
  At each ODE step in [t_a, t_b]:
    p  = σ(text_head(x̂_1))        # text prediction via dedicated text-latent classifier
    m  = (q > τ_hi) & (p < τ_lo)  # CT has evidence but text doesn't mention it
    g  = -Σ_k m_k · ∇_{x̂_1} log p_k
    g⊥ = g - λ·<g,v>/||v||² · v
    g̃  = g⊥ · clamp(||v|| / ||g⊥||)
    v  ← v - γ(t) · g̃
    z  ← z + Δt · v

Usage:
    cd /path/to/VeloRad/src
    python ../scripts/gen_guided_v2.py \\
        --checkpoint /path/to/checkpoints/VeloRad_ckp_bce/checkpoint_25000 \\
        --out ../eval_results/guided_v2_test.jsonl --num_samples 300 --gamma_max 0.05
"""

import argparse
import copy
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoTokenizer, T5Config

from configs.config import load_config_from_yaml, load_sampling_configs
from modules.model import ELF_models
from modules.ct_proj import CTConditionProjector
from utils.checkpoint_utils import find_latest_checkpoint
from utils.data_utils import get_pad_token_id
from utils.ct_rate_dataset import CTRateDataset
from utils.sampling_utils import get_sampling_steps, _ode_step
from utils.generation_utils import (
    mask_after_eos, _dlm_decode_batch, _CTContextWrapper, restore_cond,
)

DEFAULT_CKPT_DIR    = "/path/to/checkpoints/VeloRad_ckp_bce"
DEFAULT_CONFIG      = os.path.join(REPO_ROOT, "src/configs/training_configs/train_ct2report_v2.yml")
DEFAULT_PARQUET     = "/path/to/CT-RATE/patch_tokens/patch_token_index_valid.parquet"
DEFAULT_REPORT_CSV  = "/path/to/CT-RATE/dataset/radiology_text_reports/validation_reports.csv"
DEFAULT_HF_CACHE    = os.path.join(REPO_ROOT, "hf_cache")
DEFAULT_SAMP_CFG    = os.path.join(REPO_ROOT, "src/configs/sampling_configs/cond_sampling_configs.yml")
DEFAULT_TEXT_HEAD   = "/path/to/VeloRad/checkpoints/text_head.pt"


class BCEHead(nn.Module):
    """Cross-attention pooler for CT embeddings (matches BCE checkpoint arch)."""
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
    """Cross-attention pooler trained on GT T5 latents (dedicated p-signal)."""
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


def _generate_samples_guided(
    model, z, t_steps, cond_seq, cond_seq_mask,
    config, cfg_scale, self_cond_cfg_scale,
    bce_head, text_head,
    q,              # (B, 18) CT evidence, pre-computed
    t_a=0.2, t_b=0.8,
    gamma_max=0.05,
    tau_hi=0.5, tau_lo=0.3,
    lam=0.5,
):
    batch_size, max_length, d_model = z.shape
    step_kwargs = dict(
        model=model, config=config,
        cfg_scale=cfg_scale, self_cond_cfg_scale=self_cond_cfg_scale,
        cond_seq=cond_seq, cond_seq_mask=cond_seq_mask,
    )

    z      = restore_cond(z, cond_seq, cond_seq_mask)
    x_pred = restore_cond(torch.zeros_like(z), cond_seq, cond_seq_mask)

    use_bf16 = bool(getattr(config, "use_bf16", True)) and z.is_cuda

    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            n = t_steps.shape[0]
            for i in range(n - 2):
                t      = t_steps[i].item()
                t_next = t_steps[i + 1].item()
                dt     = t_next - t
                z_prev = z.clone()

                z, x_pred = _ode_step(z=z, t=t, t_next=t_next,
                                       x_pred_prev=x_pred, **step_kwargs)

                if t_a <= t <= t_b:
                    v = (z - z_prev) / (abs(dt) + 1e-8)

                    x_fp32 = x_pred.float().detach()
                    x_fp32.requires_grad_(True)

                    with torch.enable_grad():
                        # p from TextHead (trained on GT T5 latents)
                        logits = text_head(x_fp32)
                        p      = torch.sigmoid(logits)

                        m = ((q > tau_hi) & (p.detach() < tau_lo)).float()

                        if m.sum() > 0:
                            loss = -(m * torch.log(p + 1e-8)).sum()
                            g    = torch.autograd.grad(loss, x_fp32)[0]

                    if m.sum() > 0:
                        g = g.to(z.dtype)
                        v_flat = v.reshape(-1)
                        g_flat = g.reshape(-1)

                        v_norm_sq = (v_flat * v_flat).sum() + 1e-8
                        g_perp    = g - lam * (g_flat * v_flat).sum() / v_norm_sq * v

                        v_norm    = v.norm() + 1e-8
                        gp_norm   = g_perp.norm() + 1e-8
                        g_clamped = g_perp * torch.clamp(v_norm / gp_norm, max=1.0)

                        gamma = gamma_max * (1.0 - t / t_b)
                        z = z - dt * gamma * g_clamped

            # Last step (no guidance)
            z, x_pred = _ode_step(z=z, t=t_steps[-2].item(), t_next=t_steps[-1].item(),
                                   x_pred_prev=x_pred, **step_kwargs)
    return z


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",       default=None)
    p.add_argument("--config",           default=DEFAULT_CONFIG)
    p.add_argument("--parquet",          default=DEFAULT_PARQUET)
    p.add_argument("--report_csv",       default=DEFAULT_REPORT_CSV)
    p.add_argument("--out",              default=os.path.join(REPO_ROOT, "eval_results/guided_v2_generated.jsonl"))
    p.add_argument("--hf_cache",         default=DEFAULT_HF_CACHE)
    p.add_argument("--samp_cfg",         default=DEFAULT_SAMP_CFG)
    p.add_argument("--text_head_ckpt",   default=DEFAULT_TEXT_HEAD)
    p.add_argument("--bce_head_ckpt",    default=None,
                   help="Load bce_head from a separate checkpoint (for CE-40k backbone runs)")
    p.add_argument("--batch_size",       type=int,   default=8)
    p.add_argument("--device",           default="cuda:0")
    p.add_argument("--num_samples",      type=int,   default=None)
    p.add_argument("--rank",             type=int,   default=0)
    p.add_argument("--world_size",       type=int,   default=1)
    p.add_argument("--cfg_scale",        type=float, default=None)
    p.add_argument("--sc_cfg_scale",     type=float, default=None)
    p.add_argument("--gamma_max",        type=float, default=0.05)
    p.add_argument("--tau_hi",           type=float, default=0.5)
    p.add_argument("--tau_lo",           type=float, default=0.3)
    p.add_argument("--t_a",              type=float, default=0.2)
    p.add_argument("--t_b",              type=float, default=0.8)
    p.add_argument("--lam",              type=float, default=0.5)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    print(f"Device: {device}")
    print(f"Guidance: gamma_max={args.gamma_max}, tau_hi={args.tau_hi}, "
          f"tau_lo={args.tau_lo}, t_a={args.t_a}, t_b={args.t_b}")

    config = load_config_from_yaml(args.config)
    config.ct_preload_to_ram = False
    os.environ["HF_HOME"] = args.hf_cache

    t5_cfg = T5Config.from_pretrained(config.encoder_model_name, cache_dir=args.hf_cache)
    encoder_d_model = t5_cfg.d_model
    tokenizer = AutoTokenizer.from_pretrained(config.encoder_model_name, cache_dir=args.hf_cache)
    pad_token_id = get_pad_token_id(tokenizer, getattr(config, "pad_token", "pad"))
    eos_token_id = tokenizer.eos_token_id

    print("Loading validation dataset...")
    dataset = CTRateDataset(
        parquet_path=args.parquet, tokenizer=tokenizer,
        n_ct_tokens=config.ct_max_tokens, report_max_len=config.max_length,
        report_csv=args.report_csv,
    )
    total    = len(dataset)
    n_samples = args.num_samples or total
    indices  = list(range(args.rank, min(n_samples, total), args.world_size))
    print(f"Val size: {total}, generating: {n_samples}, rank {args.rank}/{args.world_size} → {len(indices)} samples")

    ckpt_path = args.checkpoint or find_latest_checkpoint(DEFAULT_CKPT_DIR)
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt_file = os.path.join(ckpt_path, "checkpoint.pt") if os.path.isdir(ckpt_path) else ckpt_path
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    print(f"  step={ckpt.get('step', '?')}")

    sampling_configs = load_sampling_configs(args.samp_cfg)
    sc = sampling_configs[0]
    num_steps    = sc.num_sampling_steps[0]
    cfg_scale    = args.cfg_scale    if args.cfg_scale    is not None else float(sc.cfgs[0])
    sc_cfg_scale = args.sc_cfg_scale if args.sc_cfg_scale is not None else float(sc.self_cond_cfg_scales[0])
    print(f"Sampling: steps={num_steps}, cfg={cfg_scale}, sc_cfg={sc_cfg_scale}")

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
        ct_cross_heads=getattr(config, "ct_cross_attn_heads", None) if use_cross_attn else None,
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

    # q-signal: bce_head applied to CT embeddings
    bce_head = BCEHead(d_model=encoder_d_model, n_classes=18).to(device).eval()
    if args.bce_head_ckpt:
        bce_ckpt_file = (os.path.join(args.bce_head_ckpt, "checkpoint.pt")
                         if os.path.isdir(args.bce_head_ckpt) else args.bce_head_ckpt)
        bce_ckpt = torch.load(bce_ckpt_file, map_location="cpu", weights_only=False)
        bce_head.load_state_dict(bce_ckpt["bce_head"])
        print(f"  bce_head loaded from {args.bce_head_ckpt} (q-signal).")
    else:
        bce_head.load_state_dict(ckpt["bce_head"])
        print("  bce_head loaded from main checkpoint (q-signal).")

    # p-signal: TextHead trained on GT T5 latents
    text_head = TextHead(d_model=encoder_d_model, n_classes=18).to(device).eval()
    th_ckpt = torch.load(args.text_head_ckpt, map_location="cpu", weights_only=False)
    text_head.load_state_dict(th_ckpt["state_dict"])
    print(f"  TextHead loaded from {args.text_head_ckpt} "
          f"(epoch={th_ckpt.get('epoch','?')}, val_auc={th_ckpt.get('val_auc',float('nan')):.4f}) (p-signal).")

    param_dtype = next(eval_model.parameters()).dtype
    g_rng = torch.Generator(device="cpu").manual_seed(config.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out_shard = args.out.replace(".jsonl", f"_rank{args.rank}.jsonl")
    results = []

    for batch_start in tqdm(range(0, len(indices), args.batch_size), desc=f"GPU{args.rank} gen_guided_v2"):
        batch_idx = indices[batch_start: batch_start + args.batch_size]

        ct_latents, vol_names = [], []
        for idx in batch_idx:
            sample = dataset[idx]
            ct_latents.append(sample["ct_latent"])
            vol_names.append(sample.get("volume_name", f"sample_{idx}"))

        max_ct = max(x.shape[0] for x in ct_latents)
        ct_arr = np.zeros((len(batch_idx), max_ct, ct_latents[0].shape[1]), dtype=np.float32)
        for i, ct in enumerate(ct_latents):
            ct_arr[i, :ct.shape[0]] = ct
        ct_latent_t = torch.from_numpy(ct_arr).to(device, dtype=param_dtype)

        with torch.no_grad():
            ct_emb = ct_proj(ct_latent_t).to(param_dtype)
            q = torch.sigmoid(bce_head(ct_emb.float())).detach()  # (B, 18)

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

        latent = _generate_samples_guided(
            model=active_model, z=z, t_steps=t_steps,
            cond_seq=cond_seq, cond_seq_mask=cond_seq_mask,
            config=config, cfg_scale=cfg_scale, self_cond_cfg_scale=sc_cfg_scale,
            bce_head=bce_head, text_head=text_head, q=q,
            t_a=args.t_a, t_b=args.t_b,
            gamma_max=args.gamma_max, tau_hi=args.tau_hi,
            tau_lo=args.tau_lo, lam=args.lam,
        )

        with torch.no_grad():
            predicted_ids = _dlm_decode_batch(
                z=latent, model=active_model, t_final_val=t_steps[-1].item(),
                config=config, self_cond_cfg_scale=sc_cfg_scale,
            )

        predicted_ids = mask_after_eos(
            predicted_ids, eos_token_id=eos_token_id, pad_token_id=pad_token_id)

        for i, global_idx in enumerate(batch_idx):
            text = tokenizer.decode(predicted_ids[i].detach().cpu().numpy(), skip_special_tokens=True)
            results.append({"id": global_idx, "volume_name": vol_names[i], "generated": text})

        if batch_start == 0:
            print(f"  Sample: {results[-1]['generated'][:120]}")

    with open(out_shard, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[rank {args.rank}] Saved {len(results)} samples → {out_shard}")


if __name__ == "__main__":
    main()
