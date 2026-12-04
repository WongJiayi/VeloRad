"""
Offline CT latent extraction -> HuggingFace Arrow dataset.

Each output sample:
  {
    "ct_latent": np.float32 [1024, 1024],   # 2 CT blocks concatenated
    "input_ids": list[int],                  # T5-small tokenized report, padded to REPORT_MAXLEN
  }

Run once before training:
  python scripts/prepare_ct_dataset.py
"""

import os
import glob
import json
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from datasets import Dataset

# VQ-VAE source lives in the user's modeling package
sys.path.append("/path/to")
from modeling.cttatitok import CT_TATiTok

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
VQ_CFG    = "/path/to/modeling/vq_vae_config.yaml"
VQ_CKPT   = "/path/to/checkpoints/"
VIDEO_DIR = "/path/to/checkpoints/"
TEXT_DIR  = "/path/to/CT-RATE/report_json/train"
OUT_DIR   = "/path/to/checkpoints/"
T5_NAME   = "t5-small"

BLOCK_D      = 32    # frames per CT block
REPORT_MAXLEN = 256  # max report token length (pad/truncate to this)
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Load models
# ---------------------------------------------------------------------------
print(f"Loading VQ-VAE from {VQ_CKPT} ...")
vq_cfg = OmegaConf.load(VQ_CFG)
vqvae  = CT_TATiTok(vq_cfg)
ckpt   = torch.load(VQ_CKPT, map_location="cpu")
state_dict = ckpt["model"] if "model" in ckpt else ckpt
vqvae.load_state_dict(state_dict, strict=False)
vqvae  = vqvae.to(DEVICE).eval()
print("VQ-VAE loaded.")

print(f"Loading T5 tokenizer: {T5_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(T5_NAME)
print("Tokenizer loaded.")


def get_report_text(json_path: str) -> str:
    """Build a plain-text report string from a GPT-structured JSON."""
    with open(json_path) as f:
        data = json.load(f)
    findings = []
    for organ, content in data.items():
        if organ == "general":
            continue
        if isinstance(content, dict):
            finding = content.get("findings")
            if finding and finding != "not_examined":
                findings.append(f"{organ}: {finding}")
    gen_info = data.get("general", "not_examined")
    if gen_info and gen_info != "not_examined":
        findings.append(f"General: {gen_info}")
    return " ".join(findings) if findings else "CT scan study."


# ---------------------------------------------------------------------------
# Iterate videos
# ---------------------------------------------------------------------------
try:
    from decord import VideoReader, cpu as decord_cpu
    USE_DECORD = True
except ImportError:
    import cv2
    USE_DECORD = False
    print("decord not found, falling back to cv2.")


def read_frames(video_path: str, n_frames: int) -> np.ndarray:
    """Return (n_frames, H, W) uint8 grayscale frames."""
    if USE_DECORD:
        vr    = VideoReader(video_path, ctx=decord_cpu(0))
        total = len(vr)
        if total >= n_frames:
            idx = list(range(n_frames))
        else:
            idx = np.linspace(0, total - 1, n_frames).astype(int).tolist()
        frames = vr.get_batch(idx).asnumpy()          # (N, H, W, C)
        return frames.mean(-1).astype(np.uint8)        # (N, H, W)
    else:
        cap    = cv2.VideoCapture(video_path)
        frames = []
        while len(frames) < n_frames:
            ret, fr = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        cap.release()
        if not frames:
            raise ValueError(f"No frames read from {video_path}")
        if len(frames) < n_frames:
            while len(frames) < n_frames:
                frames.append(frames[-1])
        return np.stack(frames[:n_frames])


video_files = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")))
print(f"Found {len(video_files)} video files.")

records = []
skipped = 0

for i, vf in enumerate(video_files):
    name = os.path.splitext(os.path.basename(vf))[0]
    jf   = os.path.join(TEXT_DIR, f"{name}.json")
    if not os.path.exists(jf):
        skipped += 1
        continue

    try:
        gray = read_frames(vf, BLOCK_D * 2)   # (64, H, W)
    except Exception as e:
        print(f"[WARN] skip {name}: {e}")
        skipped += 1
        continue

    # Normalise to [-1, 1] and split into two blocks
    ft = (torch.from_numpy(gray.astype(np.float32)) / 127.5) - 1.0  # (64, H, W)
    b1 = ft[:BLOCK_D].unsqueeze(0).unsqueeze(0).to(DEVICE)   # (1, 1, 32, H, W)
    b2 = ft[BLOCK_D:].unsqueeze(0).unsqueeze(0).to(DEVICE)   # (1, 1, 32, H, W)

    with torch.no_grad():
        z1, _ = vqvae.encode(b1)   # [1, 512, 1024]
        z2, _ = vqvae.encode(b2)   # [1, 512, 1024]

    ct_latent = torch.cat([z1, z2], dim=1).squeeze(0).cpu().float().numpy()
    # shape: [1024, 1024], stored as float32 (Arrow handles float32 natively)

    text = get_report_text(jf)
    toks = tokenizer(
        text,
        max_length=REPORT_MAXLEN,
        padding="max_length",
        truncation=True,
        return_tensors=None,
    ).input_ids

    records.append({"ct_latent": ct_latent, "input_ids": toks})

    if (i + 1) % 100 == 0:
        print(f"  processed {i + 1}/{len(video_files)}, collected {len(records)}, skipped {skipped}")

print(f"\nTotal collected: {len(records)}, skipped: {skipped}")

# ---------------------------------------------------------------------------
# Save as HF Arrow datasets (90/10 split)
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
n     = len(records)
split = int(n * 0.9)

print(f"Saving {split} train samples to {OUT_DIR}/train ...")
Dataset.from_list(records[:split]).save_to_disk(os.path.join(OUT_DIR, "train"))

print(f"Saving {n - split} val samples to {OUT_DIR}/val ...")
Dataset.from_list(records[split:]).save_to_disk(os.path.join(OUT_DIR, "val"))

print(f"\nDone: {split} train, {n - split} val  -> {OUT_DIR}")