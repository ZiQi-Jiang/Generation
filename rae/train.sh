############ This stage: Explo


#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate sslfm
conda activate sslfm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

timestamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)

# train on single point[0,0] ==> RAE Decoder using L2
accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
  --module rae.train_fm_decoder \
  --timestamp rae/decoder/l1_lpips_t0_n08_"$timestamp" \
  --data_backend pil \
  --data_path ./data/imagenet/images/train \
  --image_size 256 \
  --ema_decay 0.9978 \
  --min_lr 2e-5 \
  --epochs 16 \
  --t_max 0 \
  --t_min 0 \
  --loss_type l1 \
  --use_lpips \
  --noise_aug_scale 0.8 \
  --warmup_epochs 1 \
  --global_batch_size 512 \
  --blr 2e-4 

accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
  --module rae.train_fm_decoder \
  --timestamp rae/decoder/l1_lpips_gan_t0_n08_"$timestamp" \
  --data_backend pil \
  --data_path ./data/imagenet/images/train \
  --image_size 256 \
  --ema_decay 0.9978 \
  --min_lr 2e-5 \
  --epochs 16 \
  --t_max 0 \
  --t_min 0 \
  --loss_type l1 \
  --use_lpips \
  --use_gan \
  --noise_aug_scale 0.8 \
  --warmup_epochs 1 \
  --global_batch_size 512 \
  --blr 2e-4 

accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
  --module rae.train_fm_decoder \
  --timestamp rae/decoder/l2_lpips_fm_n08_"$timestamp" \
  --data_backend pil \
  --data_path ./data/imagenet/images/train \
  --image_size 256 \
  --ema_decay 0.9978 \
  --min_lr 2e-5 \
  --epochs 16 \
  --t_max 1 \
  --t_min 0 \
  --loss_type l2 \
  --use_lpips \
  --noise_aug_scale 0.8 \
  --warmup_epochs 1 \
  --global_batch_size 512 \
  --blr 2e-4 

accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
  --module rae.train_fm_decoder \
  --timestamp rae/decoder/l2_lpips_t0_n08_"$timestamp" \
  --data_backend pil \
  --data_path ./data/imagenet/images/train \
  --image_size 256 \
  --ema_decay 0.9978 \
  --min_lr 2e-5 \
  --epochs 16 \
  --t_max 0 \
  --t_min 0 \
  --loss_type l2 \
  --use_lpips \
  --noise_aug_scale 0.8 \
  --warmup_epochs 1 \
  --global_batch_size 512 \
  --blr 2e-4 
# accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
#   --module rae.train_fm_decoder_purel2 \
#   --timestamp rae/decoder/l2_t0_n08_"$timestamp" \
#   --data_backend pil \
#   --data_path ./data/imagenet/images/train \
#   --image_size 256 \
#   --ema_decay 0.9978 \
#   --min_lr 2e-5 \
#   --epochs 16 \
#   --t_max 0 \
#   --t_min 0 \
#   --noise_aug_scale 0.8 \
#   --warmup_epochs 1 \
#   --global_batch_size 512 \
#   --blr 2e-4 

# accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
#   --module rae.train_fm_decoder_purel2 \
#   --timestamp rae/decoder/l2_t0_n00_"$timestamp" \
#   --data_backend pil \
#   --data_path ./data/imagenet/images/train \
#   --image_size 256 \
#   --ema_decay 0.9978 \
#   --min_lr 2e-5 \
#   --epochs 16 \
#   --t_max 0 \
#   --t_min 0 \
#   --noise_aug_scale 0.0 \
#   --warmup_epochs 1 \
#   --global_batch_size 512 \
#   --blr 2e-4 

# # train decoder on [0, 1], different aug scale
# accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
#   --module rae.train_fm_decoder_purel2 \
#   --timestamp rae/decoder/l2_fm_n00_"$timestamp" \
#   --data_backend pil \
#   --data_path ./data/imagenet/images/train \
#   --image_size 256 \
#   --ema_decay 0.9978 \
#   --min_lr 2e-5 \
#   --epochs 16 \
#   --t_max 1 \
#   --t_min 0 \
#   --noise_aug_scale 0.0 \
#   --warmup_epochs 1 \
#   --global_batch_size 512 \
#   --blr 2e-4 

# accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
#   --module rae.train_fm_decoder_purel2 \
#   --timestamp rae/decoder/l2_fm_n08_"$timestamp" \
#   --data_backend pil \
#   --data_path ./data/imagenet/images/train \
#   --image_size 256 \
#   --ema_decay 0.9978 \
#   --min_lr 2e-5 \
#   --epochs 16 \
#   --t_max 1 \
#   --t_min 0 \
#   --noise_aug_scale 0.8 \
#   --warmup_epochs 1 \
#   --global_batch_size 512 \
#   --blr 2e-4 
# accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
#   --module rae.train_rae_decoder \
#   --timestamp rae/decoder/"$timestamp" \
#   --data_backend pil \
#   --data_path ./data/imagenet/images/train \
#   --image_size 256 \
#   --ema_decay 0.9978 \
#   --min_lr 2e-5 \
#   --epochs 16 \
#   --warmup_epochs 1 \
#   --global_batch_size 512 \
#   --blr 2e-4 


  # Stage 2
# accelerate launch --mixed_precision=no \
#   --multi_gpu --num_processes 8 \
#   --module rae.train_ddtdh \
#   --dit_type DDTDH-XL \
#   --timestamp rae/ddtdh/"$timestamp" \
#   --data_backend pil \
#   --data_path ./data/imagenet/images/train \
#   --image_size 256 \
#   --global_batch_size 1024 \
#   --epochs 20 \
#   --ema_decay 0.9995 \
#   --P_mean -1.935600505 \
#   --P_std 1.0 \
#   --drop_class 0.1 \
#   --seed 42