

# RCM
# global scale: (0.08, 1.0), no local views


#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sslfm

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# accelerate launch \
#   --multi_gpu \
#   --num_processes 8 \
#   --mixed_precision bf16 \
#   epg/train_rcm.py \
#   --epochs 600 \
#   --dit_type 'RCM-B/16' \
#   --blr 5e-5

accelerate launch \
  --multi_gpu \
  --num_processes 8 \
  --mixed_precision bf16 \
  epg/train_epg.py \
  --epochs 240 \
  --rcm_checkpoint ./data/official_ckpts/rcm_b_16.pth \
  --dit_type 'EPG-B/16' \
  --blr 2.5e-5


accelerate launch \
  --multi_gpu \
  --num_processes 8 \
  --mixed_precision bf16 \
  epg/train_epg.py \
  --epochs 80 \
  --rcm_checkpoint ./data/official_ckpts/rcm_b_16.pth \
  --dit_type 'EPG-XL/16' \
  --blr 2.5e-5

#our rcm
accelerate launch \
  --multi_gpu \
  --num_processes 8 \
  --mixed_precision bf16 \
  epg/train_epg.py \
  --epochs 240 \
  --rcm_checkpoint ./exp/epg/rcm/20261129_070657/epoch_500.pth \
  --dit_type 'EPG-B/16' \
  --blr 2.5e-5


accelerate launch \
  --multi_gpu \
  --num_processes 8 \
  --mixed_precision bf16 \
  epg/train_epg.py \
  --epochs 80 \
  --rcm_checkpoint ./exp/epg/rcm/20261129_070657/epoch_500.pth \
  --dit_type 'EPG-XL/16' \
  --blr 2.5e-5