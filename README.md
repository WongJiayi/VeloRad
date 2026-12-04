# VeloRad: Modality-Agnostic Radiology Reports Without Autoregression

Official PyTorch implementation of **VeloRad**, a non-autoregressive radiology report generator
based on continuous flow matching in a frozen text-encoder latent space (no LLM decoder).

Weights: [huggingface.co/EnyaWoooo/VeloRad](https://huggingface.co/EnyaWoooo/VeloRad)

## Model Overview

<p align="center">
  <img src="assets/overview.png" alt="VeloRad overview" width="100%">
</p>

VeloRad is an end-to-end continuous-diffusion model for radiology report generation: a single model
maps the input scan directly to the Findings text, without autoregression and without an LLM decoder,
and generalizes across imaging modalities. It has ~1.1B parameters in total: ~0.8B trainable for the
report generator (flow-matching backbone + conditioning module) plus the ~0.3B
[SigVLP](https://arxiv.org/abs/2602.21735) 3D CT vision encoder, which is kept frozen. It consists of:

- **CT vision encoder** (~0.3B, frozen): the [SigVLP](https://arxiv.org/abs/2602.21735) encoder turns the input CT
  volume into 1024-d patch tokens; its code and weights are released with SigVLP, not in this
  repository. For chest X-ray it is swapped for a frozen 2D SigLIP encoder.
- **Flow-matching backbone** (652M): a 32-layer transformer trained with continuous flow
  matching on text latents, pre-trained on general text and fine-tuned on radiology data.
- **Imaging conditioning module** (~148M): a Perceiver pooler compresses the patch tokens
  to 64 query vectors, which are injected into every transformer block via per-layer cross-attention.
- **Training objective**: flow matching with a decoder auxiliary loss; demonstrated on
  CT-RATE using radiologist Findings sections as generation targets.

## Repository Structure

```
VeloRad/
├── requirements.txt
├── LICENSE
├── assets/overview.png                   # Method overview figure
├── src/
│   ├── train.py                          # Main training entry point
│   ├── train_step.py                     # Single-step train/eval logic
│   ├── eval.py                           # Sampling + NLG metric eval
│   ├── generation.py                     # ODE/SDE sampler
│   ├── configs/
│   │   ├── config.py                     # Config loader
│   │   ├── training_configs/
│   │   │   ├── train_ct2report_v2.yml    # Main VeloRad config (v2 arch)
│   │   │   └── train_ct2report.yml       # Earlier config (v1, for reference)
│   │   └── sampling_configs/
│   │       ├── cond_sampling_configs.yml # Conditional (CT2Report) sampling
│   │       └── uncond_sampling_configs.yml
│   ├── modules/
│   │   ├── model.py                      # Flow-matching transformer (backbone)
│   │   ├── ct_proj.py                    # CT Perceiver + cross-attention projector
│   │   ├── layers.py                     # Transformer blocks, attention
│   │   └── t5_encoder.py                 # T5-small text encoder wrapper
│   └── utils/
│       ├── ct_rate_dataset.py            # CT-RATE Dataset / DataLoader
│       ├── data_utils.py                 # Tokenization, padding utilities
│       ├── sampling_utils.py             # ODE/SDE schedule helpers
│       ├── generation_utils.py           # Batched generation helpers
│       ├── metrics_utils.py              # BLEU, ROUGE, METEOR, RadBERT F1
│       ├── encoder_utils.py              # T5 encoding helpers
│       ├── train_utils.py                # LR scheduling, EMA
│       ├── checkpoint_utils.py           # Save / load / resume
│       ├── logging_utils.py              # W&B + console logging
│       └── muon_utils.py                 # Muon optimizer
└── scripts/
    ├── launch.sh                         # Unified torchrun launcher
    ├── run_ct2report_v2.sh               # Training launch script
    ├── prepare_ct_dataset.py             # Offline CT latent extraction
    ├── gen_full_val.py                   # Full validation set generation
    ├── gen_guided_v2.py                  # Inference-time recall guidance
    ├── evaluate.py                       # Clinical + NLG evaluation pipeline
    ├── eval_ppl.py                       # Generative perplexity
    ├── eval_bce_auc.py                   # BCE head AUC evaluation
    ├── eval_text_head_auc.py             # Text-latent classifier AUC
    └── train_text_head.py                # Train text-latent finding classifier
```

## Installation

```bash
conda create -n velorad python=3.10 -y
conda activate velorad
pip install -r requirements.txt
```

The offline CT latent extraction (`scripts/prepare_ct_dataset.py`) additionally needs
`omegaconf`, `decord` and `opencv-python`.

## Data Preparation

CT-RATE is publicly available at [https://huggingface.co/datasets/ibrahimhamamci/CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE).

After downloading, run the offline CT latent extraction. This step needs the [SigVLP](https://arxiv.org/abs/2602.21735) CT
encoder (`modeling.cttatitok.CT_TATiTok`) and its checkpoint, which are **not** part of
this repository (see the SigVLP release); set `VQ_CFG`, `VQ_CKPT`, `VIDEO_DIR`, `TEXT_DIR` and `OUT_DIR` at the top of
the script before running:

```bash
python scripts/prepare_ct_dataset.py
```

This produces a `.parquet` index file mapping each CT volume to its pre-extracted
patch token embeddings. Update the `ct_parquet_path` / `ct_parquet_valid_path` fields
in `src/configs/training_configs/train_ct2report_v2.yml` to point to these files.

## Training

Edit the path fields in `src/configs/training_configs/train_ct2report_v2.yml`:

| Field | Description |
|---|---|
| `ct_parquet_path` | Path to training patch-token parquet |
| `ct_parquet_valid_path` | Path to validation patch-token parquet |
| `ct_report_csv_train` | CT-RATE `train_reports.csv` |
| `ct_report_csv_valid` | CT-RATE `validation_reports.csv` |
| `pretrained_checkpoint` | ELF-L backbone pre-trained with flow matching on OpenWebText (PyTorch `.pt`) |
| `output_dir` | Where checkpoints are saved |

Then launch training (4 GPUs example):

```bash
NGPU=4 bash scripts/launch.sh train src/configs/training_configs/train_ct2report_v2.yml
```

Or use the convenience script (edit paths inside first):

```bash
bash scripts/run_ct2report_v2.sh
```

## Inference

Download the pretrained CT-RATE checkpoint (step 40k, EMA weights, ~3.2 GB fp32):

```bash
huggingface-cli download EnyaWoooo/VeloRad --local-dir weights
```

The paper's CT-RATE numbers use 64 ODE steps, CFG 1 and self-conditioning CFG 1:

```yaml
# samp_paper.yml
- sampling_method: ode
  num_sampling_steps: [64]
  cfgs: [1]
  self_cond_cfg_scales: [1]
  time_schedule: logit_normal
```

Generate reports for the full CT-RATE validation set:

```bash
# from the repository root
python scripts/gen_full_val.py \
    --checkpoint weights/velorad_ctrate_40k.pt \
    --samp_cfg samp_paper.yml \
    --parquet /path/to/patch_token_index_valid.parquet \
    --report_csv /path/to/CT-RATE/radiology_text_reports/validation_reports.csv \
    --out eval_results/full_val_generated.jsonl
```

For multi-GPU generation, launch one process per GPU with `--rank` / `--world_size`.

For inference-time recall guidance (requires a trained `TextHead`):

```bash
python scripts/gen_guided_v2.py \
    --checkpoint /path/to/checkpoints/VeloRad_ckp/checkpoint_XXXXX \
    --text_head_ckpt /path/to/checkpoints/text_head.pt
```

## Evaluation

**Clinical + NLG metrics** (RadBERT F1, BLEU, ROUGE, METEOR). Requires the CT-RATE
validation labels/reports and the RadBERT classifier checkpoint (default:
`hf_cache/RadBertClassifier.pth`; override with `--radbert_ckp`):

```bash
python scripts/evaluate.py \
    --gen eval_results/full_val_generated.jsonl \
    --out eval_results/
```

**Generative perplexity** (GPT-2 Large):

```bash
python scripts/eval_ppl.py \
    --input eval_results/full_val_generated.jsonl
```

**BCE head AUC** (CT evidence vs. text prediction):

```bash
python scripts/eval_bce_auc.py \
    --checkpoint /path/to/checkpoints/VeloRad_ckp/checkpoint_XXXXX
```

## Training the Text-Latent Classifier

The `TextHead` is a small cross-attention classifier trained on T5-encoded ground-truth
reports to predict 18 CT-RATE abnormality labels from text latents. It is used as the
guidance signal in `gen_guided_v2.py`.

```bash
python scripts/train_text_head.py --epochs 20 --device cuda:0
```

## Acknowledgements

The flow-matching backbone builds on Embedded Language Flows (ELF). Experiments use the
[CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) dataset.

## Citation

If you use this code, please cite our paper (BibTeX will be added after publication).

## License

MIT, see [LICENSE](LICENSE).
