#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sslfm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

timestamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)

run_fm() {
    local tag="$1" module="$2" space="$3" scheduler="$4"
    shift 4

    accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
        --module "rae.$module" \
        --timestamp "rae/decoder/${tag}_${timestamp}" \
        --data_backend pil \
        --data_path ./data/imagenet/images/train \
        --image_size 256 \
        --epochs 16 \
        --global_batch_size 512 \
        --warmup_epochs 1 \
        --blr 2e-4 \
        --min_lr 2e-5 \
        --ema_decay 0.9978 \
        --seed 0 \
        --noise_aug_scale 0.8 \
        --loss_type l2 \
        --loss_space "$space" \
        --t_scheduler "$scheduler" \
        --t_min 0 \
        --t_max 1 \
        "$@"
}

direct=train_fm_decoder
cond=train_conditional_fm_decoder

# A2
run_fm A2_cond_x "$cond" x uniform

# B2
run_fm B2_cond_x_lp "$cond" x uniform --use_lpips

# C1 & C2
run_fm C1_dir_v_lp "$direct" v uniform --use_lpips
run_fm C2_cond_v_lp "$cond" v uniform --use_lpips

# D1 & D2
run_fm D1_dir_v_ln "$direct" v logit-norm --use_lpips --P_mean 0 --P_std 1
run_fm D2_cond_v_ln "$cond" v logit-norm --use_lpips --P_mean 0 --P_std 1