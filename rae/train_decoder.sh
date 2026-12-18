############ This stage: Explo


#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate sslfm
conda activate sslfm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

timestamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
  --module rae.train_rae_decoder \
  --timestamp rae/decoder/"$timestamp" \
  --data_backend pil \
  --data_path ./data/imagenet/images/train \
  --image_size 256 \
  --ema_decay 0.9978 \
  --min_lr 2e-5 \
  --epochs 16 \
  --warmup_epochs 1 \
  --global_batch_size 512 \
  --blr 2e-4 