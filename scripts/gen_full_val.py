"""
gen_full_val.py — Generate reports for all validation samples using the trained ELF-L v2 model.

Usage:
    cd /path/to/VeloRad/src
    python ../scripts/gen_full_val.py [--checkpoint PATH] [--out PATH] [--batch_size N] [--device cuda:0]

Defaults use the latest checkpoint in /path/to/checkpoints/VeloRad_ckp/.
Output: a single JSONL with {"id": int, "volume_name": str, "generated": str} per line.
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from configs.config import load_config_from_yaml, load_sampling_configs
from modules.model import ELF_models
from modules.t5_encoder import get_encoder
from modules.ct_proj import CTConditionProjector
from utils.checkpoint_utils import find_latest_checkpoint
from utils.data_utils import get_pad_token_id
from utils.ct_rate_dataset import CTRateDataset
from utils.encoder_utils import encode_text
from utils.sampling_utils import get_sampling_steps
from utils.generation_utils import (
    mask_after_eos, _generate_samples_single_batch,
    _dlm_decode_batch, _CTContextWrapper,
)

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_CKPT_DIR  = "/path/to/checkpoints/VeloRad_ckp"
DEFAULT_CONFIG    = os.path.join(REPO_ROOT, "src/configs/training_configs/train_ct2report_v2.yml")
DEFAULT_PARQUET   = "/path/to/CT-RATE/patch_tokens/patch_token_index_valid.parquet"
DEFAULT_REPORT_CSV = "/path/to/CT-RATE/dataset/radiology_text_reports/validation_reports.csv"
DEFAULT_OUT       = os.path.join(REPO_ROOT, "eval_results/full_val_generated.jsonl")
DEFAULT_HF_CACHE  = os.path.join(REPO_ROOT, "hf_cache")
DEFAULT_SAMP_CFG  = os.path.join(REPO_ROOT, "src/configs/sampling_configs/cond_sampling_configs.yml")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None,
                   help="Checkpoint path (default: latest in DEFAULT_CKPT_DIR)")
    p.add_argument("--config",     default=DEFAULT_CONFIG)
    p.add_argument("--parquet",    default=DEFAULT_PARQUET)
    p.add_argument("--report_csv", default=DEFAULT_REPORT_CSV)
    p.add_argument("--out",        default=DEFAULT_OUT)
    p.add_argument("--hf_cache",   default=DEFAULT_HF_CACHE)
    p.add_argument("--samp_cfg",   default=DEFAULT_SAMP_CFG)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device",     default="cuda:0")
    p.add_argument("--num_samples", type=int, default=None,
                   help="Limit to first N samples (default: full val set)")
    # Multi-GPU sharding: set both to run a slice of the dataset
    p.add_argument("--rank",       type=int, default=0,
                   help="This process index (0-based)")
    p.add_argument("--world_size", type=int, default=1,
                   help="Total number of parallel processes")
    p.add_argument("--cfg_scale",  type=float, default=None,
                   help="Override CFG scale (default: from sampling config)")
    p.add_argument("--sc_cfg_scale", type=float, default=None,
                   help="Override self-cond CFG scale (default: from sampling config)")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["HF_HOME"] = args.hf_cache
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Config ────────────────────────────────────────────────────────────────
    print("Loading config...")
    config = load_config_from_yaml(args.config)
    config.sampling_configs = load_sampling_configs(args.samp_cfg)
    config.ct_preload_to_ram = False

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.encoder_model_name, cache_dir=args.hf_cache
    )
    pad_token_id = get_pad_token_id(tokenizer, getattr(config, "pad_token", "pad"))
    eos_token_id = tokenizer.eos_token_id

    # ── Dataset ───────────────────────────────────────────────────────────────
    print("Loading validation dataset...")
    dataset = CTRateDataset(
        parquet_path=args.parquet,
        tokenizer=tokenizer,
        n_ct_tokens=config.ct_max_tokens,
        report_max_len=config.max_length,
        report_csv=args.report_csv,
    )
    total = args.num_samples or len(dataset)
    total = min(total, len(dataset))

    # Shard dataset across processes
    per_rank = (total + args.world_size - 1) // args.world_size
    start_idx = args.rank * per_rank
    end_idx   = min(start_idx + per_rank, total)
    n_samples = end_idx - start_idx
    print(f"Val size: {len(dataset)}, total: {total}, "
          f"rank {args.rank}/{args.world_size} → [{start_idx}, {end_idx}) = {n_samples} samples")

    # ── T5 encoder ────────────────────────────────────────────────────────────
    print("Loading T5 encoder...")
    encoder_config, encoder = get_encoder(config.encoder_model_name, torch.float32)
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    # ── ELF-L model + ct_proj ─────────────────────────────────────────────────
    print(f"Creating {config.model} model...")
    vocab_size = len(tokenizer)
    use_cross_attn = getattr(config, "ct_use_cross_attn", False)
    ct_cross_attn_heads = getattr(config, "ct_cross_attn_heads", None)
    model = ELF_models[config.model](
        text_encoder_dim=encoder_config.d_model,
        max_length=config.max_length,
        attn_drop=config.attn_dropout,
        proj_drop=config.proj_dropout,
        num_time_tokens=config.num_time_tokens,
        num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens,
        vocab_size=vocab_size,
        num_model_mode_tokens=config.num_model_mode_tokens,
        bottleneck_dim=config.bottleneck_dim,
        gradient_checkpointing=False,
        # v2: per-layer CT cross-attention
        ct_context_dim=encoder_config.d_model if use_cross_attn else None,
        ct_cross_heads=ct_cross_attn_heads if use_cross_attn else None,
    ).to(device)

    ct_proj = CTConditionProjector(
        ct_dim=config.ct_dim,
        out_dim=encoder_config.d_model,
        max_tokens=config.ct_max_tokens,
        use_perceiver=getattr(config, "ct_use_perceiver", True),
        perceiver_heads=getattr(config, "ct_perceiver_heads", 8),
    ).to(device)

    # ── Checkpoint ────────────────────────────────────────────────────────────
    ckpt_path = args.checkpoint or find_latest_checkpoint(DEFAULT_CKPT_DIR)
    print(f"Loading checkpoint: {ckpt_path}")

    ckpt_file = os.path.join(ckpt_path, "checkpoint.pt") if os.path.isdir(ckpt_path) else ckpt_path
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    print(f"  Checkpoint keys: {list(ckpt.keys())}")
    print(f"  step={ckpt.get('step', '?')}, epoch={ckpt.get('epoch', '?')}")

    # Load model weights (prefer EMA)
    import copy
    ema_params = ckpt.get("ema_params1", ckpt["params"])
    model.load_state_dict(ckpt["params"])   # initialise buffers etc.
    eval_model = copy.deepcopy(model)
    eval_model.load_state_dict(ema_params)
    eval_model = eval_model.to(device).eval()
    d_model = eval_model.text_encoder_dim

    # Load ct_proj weights
    if ckpt.get("ct_proj") is not None:
        ct_proj.load_state_dict(ckpt["ct_proj"])
        print("  ct_proj weights loaded.")
    ct_proj = ct_proj.to(device).eval()

    g = torch.Generator(device="cpu").manual_seed(config.seed)

    # ── Sampling config ───────────────────────────────────────────────────────
    sc = config.sampling_configs[0]
    num_steps      = sc.num_sampling_steps[0]
    cfg_scale      = args.cfg_scale    if args.cfg_scale    is not None else sc.cfgs[0]
    sc_cfg_scale   = args.sc_cfg_scale if args.sc_cfg_scale is not None else sc.self_cond_cfg_scales[0]
    param_dtype    = next(eval_model.parameters()).dtype
    use_cross_attn = getattr(config, "ct_use_cross_attn", False)
    print(f"Sampling: {sc.sampling_method}, steps={num_steps}, cfg={cfg_scale}, sc_cfg={sc_cfg_scale}")
    print(f"CT conditioning: cross_attn={use_cross_attn}")

    # ── Generation loop ───────────────────────────────────────────────────────
    results = []
    num_batches = (n_samples + args.batch_size - 1) // args.batch_size

    for batch_idx in tqdm(range(num_batches), desc=f"GPU{args.rank} generating"):
        local_start = batch_idx * args.batch_size
        local_end   = min(local_start + args.batch_size, n_samples)
        indices = list(range(start_idx + local_start, start_idx + local_end))

        # Manually collate batch from dataset
        ct_latents, input_ids_list, vol_names = [], [], []
        for idx in indices:
            sample = dataset[idx]
            ct_latents.append(sample["ct_latent"])
            input_ids_list.append(sample["input_ids"])
            vol_names.append(sample.get("volume_name", f"sample_{idx}"))

        # Pad input_ids to same length
        max_len = max(len(x) for x in input_ids_list)
        padded_ids = np.full((len(indices), max_len), pad_token_id, dtype=np.int64)
        for i, ids in enumerate(input_ids_list):
            padded_ids[i, :len(ids)] = ids

        # CT latents: stack (variable M → will be pooled by ct_proj)
        max_ct = max(x.shape[0] for x in ct_latents)
        ct_dim = ct_latents[0].shape[1]
        ct_arr = np.zeros((len(indices), max_ct, ct_dim), dtype=np.float32)
        for i, ct in enumerate(ct_latents):
            ct_arr[i, :ct.shape[0]] = ct

        input_ids_t  = torch.from_numpy(padded_ids).to(device).long()
        ct_latent_t  = torch.from_numpy(ct_arr).to(device, dtype=param_dtype)

        with torch.no_grad():
            # CT projection
            ct_emb = ct_proj(ct_latent_t).to(param_dtype)  # [B, N_q, d_model]

            t_steps = get_sampling_steps(
                n_steps=num_steps,
                time_schedule=sc.time_schedule,
                P_mean=config.denoiser_p_mean,
                P_std=config.denoiser_p_std,
                device=device, dtype=param_dtype,
            )

            bsz = len(indices)
            if use_cross_attn:
                # v2: CT conditioning is entirely via per-layer cross-attention.
                # cond_seq must be zeros — passing GT text here causes data leakage
                # (restore_cond would pin z to GT at every ODE step).
                cond_seq = torch.zeros(
                    (bsz, config.max_length, d_model), dtype=param_dtype, device=device
                )
                z = (torch.randn((bsz, config.max_length, d_model),
                                  generator=g, dtype=param_dtype)
                     * config.denoiser_noise_scale).to(device)
                active_model = _CTContextWrapper(eval_model, ct_emb)
                gen_length   = config.max_length
            else:
                # v1: CT prefix
                N_ct = ct_emb.shape[1]
                report_ids = input_ids_t[:, N_ct:]
                t5_attn    = (report_ids != pad_token_id).long()
                cond_seq   = encode_text(
                    input_ids=report_ids, attention_mask=t5_attn,
                    encoder=encoder,
                    latent_mean=config.latent_mean, latent_std=config.latent_std,
                    ct_prefix_emb=ct_emb,
                ).to(param_dtype)
                z_report = (torch.randn((bsz, config.max_length - N_ct, d_model),
                                         generator=g, dtype=param_dtype)
                            * config.denoiser_noise_scale).to(device)
                z = torch.cat([ct_emb, z_report], dim=1)
                active_model = eval_model
                gen_length   = config.max_length - N_ct

            # mask=zeros: no fixed conditioning positions, model generates freely
            cond_seq_mask = torch.zeros(bsz, cond_seq.shape[1], device=device, dtype=param_dtype)

            latent = _generate_samples_single_batch(
                model=active_model, generator=g, z=z,
                t_steps=t_steps,
                cond_seq=cond_seq, cond_seq_mask=cond_seq_mask,
                config=config, sampling_config=sc,
                cfg_scale=cfg_scale, self_cond_cfg_scale=sc_cfg_scale,
            )

            t_final = t_steps[-1].item()
            predicted_ids = _dlm_decode_batch(
                z=latent, model=active_model, t_final_val=t_final,
                config=config, self_cond_cfg_scale=sc_cfg_scale,
            )

        predicted_ids = mask_after_eos(predicted_ids, eos_token_id=eos_token_id, pad_token_id=pad_token_id)

        for i, global_idx in enumerate(indices):
            if use_cross_attn:
                ids_to_decode = predicted_ids[i]
            else:
                ids_to_decode = predicted_ids[i, ct_emb.shape[1]:]
            text = tokenizer.decode(ids_to_decode.detach().cpu().numpy(), skip_special_tokens=True)
            results.append({
                "id": global_idx,
                "volume_name": vol_names[i],
                "generated": text,
            })

    # ── Save (per-rank shard) ─────────────────────────────────────────────────
    if args.world_size > 1:
        shard_path = args.out.replace(".jsonl", f"_rank{args.rank}.jsonl")
    else:
        shard_path = args.out

    with open(shard_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[rank {args.rank}] Saved {len(results)} samples to {shard_path}")
    if results:
        print("Sample:", results[0]["generated"][:150])


if __name__ == "__main__":
    main()
