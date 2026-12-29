#!/usr/bin/env bash
# Run from Generation. By default, run both normalizations and all four models.
# Example: Z_NORM=768_channels EXP=fm_lp0.1 bash codex/rae/z_norm/train.sh
set -e
if ! command -v accelerate >/dev/null && [[ ${DRY_RUN:-0} != 1 ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate sslfm
fi

timestamp=${RUN_ID:-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}
data_path=${DATA_PATH:-./data/imagenet/images/train}
exp=${EXP:-all}
case "${Z_NORM:-all}" in
    all) norms=(3_channels 768_channels) ;;
    3_channels|768_channels) norms=("$Z_NORM") ;;
    *) echo "Unknown Z_NORM=$Z_NORM" >&2; exit 2 ;;
esac
case "$exp" in
    all|ddtdh|decoder|fm|fm_lp0.0|fm_lp0.1) ;;
    *) echo "Unknown EXP=$exp" >&2; exit 2 ;;
esac

run_train() {
    local name=$1 module=$2
    shift 2
    if [[ $exp != all && $exp != "$name" && ! ( $exp == fm && $name == fm_* ) ]]; then return 0; fi

    local dir="rae/z_norm/$timestamp/$norm/$name"
    local cmd=(accelerate launch --multi_gpu --num_machines 1 --num_processes 8 --mixed_precision bf16
        --module "$module" --timestamp "$dir" --z_norm "$norm"
        --data_backend pil --data_path "$data_path" --image_size 256 "$@")
    printf '%q ' "${cmd[@]}"; echo
    if [[ ${DRY_RUN:-0} == 1 ]]; then return 0; fi
    mkdir -p "exp/$(dirname "$dir")"
    mkdir "exp/$dir"
    "${cmd[@]}"
}

for norm in "${norms[@]}"; do
    # Stage 1. Noise -> z
    run_train ddtdh rae.train_ddtdh \
        --dit_type DDTDH-XL --epochs 20 --global_batch_size 1024 \
        --blr 5e-5 --warmup_epochs 0 --ema_decay 0.9995 \
        --P_mean -1.935600505 --P_std 1.0 --drop_class 0.1 --seed 42

    # Stage 2. RAE decoder with L1 + LPIPS + GAN
    run_train decoder rae.train_rae_decoder \
        --dit_type Decoder-XL/16 --epochs 16 --global_batch_size 512 \
        --blr 2e-4 --min_lr 2e-5 --warmup_epochs 1 --ema_decay 0.9978 \
        --noise_aug_scale 0.8 --seed 0

    # Stage 2. Direct FM with x prediction and velocity loss
    for lam in 0.0 0.1; do
        lpips=()
        if [[ $lam == 0.1 ]]; then lpips=(--use_lpips); fi
        run_train "fm_lp$lam" rae.train_fm_decoder \
            --dit_type JiT-XL/16 --fm_type fm --epochs 80 --save_epoch_freq 20 \
            --global_batch_size 1024 --blr 5e-5 --warmup_epochs 1 --ema_decay 0.9996 \
            --t_scheduler uniform  \
            --loss_type l2 --loss_space v --noise_aug_scale 0 --drop_class 1.0 --seed 0 \
            --lpips_lam "$lam" "${lpips[@]}"
    done
done
