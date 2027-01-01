#!/usr/bin/env bash
# Run from the Generation repository root in the sslfm environment.
set -euo pipefail

run=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
data_path=${DATA_PATH:-./data/imagenet/images/train}
launch=(accelerate launch --multi_gpu --num_machines 1 --num_processes 8 --mixed_precision bf16 --module)
if [[ ${DRY_RUN:-0} == 1 ]]; then launch=(echo "${launch[@]}"); fi

run_group() {
    local group=$1 sigma=$2
    local midpoint_type=z

    if [[ "$group" == A ]]; then
        midpoint_type=x
    fi
    local dir="rae/midpoint_bg/$run/${group}_sigma${sigma}"
    local common=(
        --data_backend pil --data_path "$data_path" --image_size 256
        --z_norm layernorm --noise_aug_scale "$sigma" --midpoint_type "$midpoint_type"
        --epochs 20 --global_batch_size 1024 --blr 5e-5 --P_std 1.0
    )

    # Stage 1. Gaussian noise -> noisy DINO features
    "${launch[@]}" rae.train_ddtdh "${common[@]}" \
        --timestamp "$dir/ddtdh" --dit_type DDTDH-XL \
        --P_mean -1.935600505 --warmup_epochs 0 --ema_decay 0.9995 \
        --drop_class 0.1 --seed 42

    # Stage 2. Noisy DINO features -> pixels
    "${launch[@]}" rae.train_fm_decoder "${common[@]}" \
        --timestamp "$dir/fm" --dit_type JiT-XL/16 --fm_type fm \
        --t_scheduler uniform --warmup_epochs 1 --ema_decay 0.9996 \
        --loss_type l2 --loss_space v --lpips_lam 0 --drop_class 1.0 --seed 42
}

run_group A 0
# run_group C 0.025
run_group H 1.0
run_group I 1.5
run_group J 2.0