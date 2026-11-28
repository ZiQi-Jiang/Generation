

# RCM
# global scale: (0.08, 1.0), no local views


#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sslfm

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

accelerate launch \
  --multi_gpu \
  --num_processes 8 \
  --mixed_precision bf16 \
  epg/train_rcm.py \
  --epochs 600 \
  --dit_type 'RCM-B/16' \
  --blr 5e-5