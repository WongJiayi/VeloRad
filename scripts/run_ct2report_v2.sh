#!/bin/bash
# VeloRad v2: flow-matching backbone + Perceiver + cross-attention + CSV reports
set -e

ENV=$(conda info --base)/envs/elf
TORCHRUN=$ENV/bin/torchrun
REPO=/path/to/VeloRad

cd $REPO/src

export PYTHONPATH=$REPO/src:$PYTHONPATH
export HF_HOME=$REPO/hf_cache

mkdir -p /path/to/checkpoints/VeloRad_ckp

$TORCHRUN \
    --nproc_per_node 4 \
    --master_port 29603 \
    train.py \
    --config configs/training_configs/train_ct2report_v2.yml
