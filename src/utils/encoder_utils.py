import torch
import numpy as np


def encode_text(
    input_ids,
    attention_mask,
    encoder,
    latent_mean,
    latent_std,
    use_bf16=True,
    ct_prefix_emb=None,
):
    """Encoder pass from text to latent with normalization.

    When ct_prefix_emb is provided, only report tokens are passed to T5.
    The T5 call is under torch.no_grad() (encoder is frozen); ct_prefix_emb
    carries gradients from CTConditionProjector and is concatenated outside
    the no_grad context so gradients flow back to ct_proj.
    """
    autocast_enabled = bool(use_bf16) and input_ids.is_cuda
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=autocast_enabled):
            latents = encoder(input_ids=input_ids, attention_mask=attention_mask, deterministic=True)
        report_latents = (latents - latent_mean) / latent_std

    if ct_prefix_emb is not None:
        # Cast report_latents to match ct_prefix_emb dtype (T5 under bf16 autocast
        # returns bf16, but ct_prefix_emb is fp32 — torch.cat requires same dtype).
        return torch.cat([ct_prefix_emb, report_latents.to(ct_prefix_emb.dtype)], dim=1)
    return report_latents


def build_self_attn_cond_masks(is_cond, is_valid, xp=np):
    """Build self-attention conditioning masks from cond/valid token flags."""
    encoder_attention_mask = (
        (is_cond[:, :, None] & is_cond[:, None, :]) |
        (~is_cond[:, :, None] & is_valid[:, None, :])
    ).astype(xp.float32)
    attention_mask = is_valid.astype(xp.float32)
    cond_seq_mask = is_cond.astype(xp.float32)
    return encoder_attention_mask, attention_mask, cond_seq_mask
