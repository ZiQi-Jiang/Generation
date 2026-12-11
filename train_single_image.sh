############ This stage: Explo


#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate sslfm
conda activate sslfm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

timestamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
export CUDA_VISIBLE_DEVICES=0
port=29500

# S size
read -r t_min t_max depth num_heads hidden_size <<< "0.4 0.4 12 6 768"

# # B size
# read -r t num_images global_batch_size num_processes depth num_heads hidden_size <<< "1.0 1 1 1 12 12 768"

# # XL size
# read -r t num_images global_batch_size num_processes depth num_heads hidden_size <<< "1.0 1 1 1 28 16 1152"


# for input_space in pixel vae rae ours; do
for input_space in pixel; do
  accelerate launch --mixed_precision=bf16  --num_processes 1 \
    --main_process_port "$port" \
    --module single_image_overfit.train_decoder \
    --input_space "$input_space" \
    --t_min "$t_min" \
    --t_max "$t_max" \
    --num_images 10 \
    --global_batch_size 10 \
    --timestamp "single_image_overfit/${input_space}_${t_min}_${t_max}_${timestamp}" \
    --data_backend pil \
    --drop_class 1.0 \
    --data_path ./data/imagenet/images/train \
    --image_size 256 \
    --num_heads $num_heads \
    --depth $depth \
    --hidden_size $hidden_size \
    --warmup_epochs 0 \
    --epochs 1000 &

  port=$((port+1))
done
wait