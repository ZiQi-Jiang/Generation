#!/usr/bin/env bash
# Run from anywhere. Use one EXP per 8-GPU node, with a shared RUN_ID.
#   bash rae/add_condition_fm_decoder/train.sh --list
#   EXP=m08_s08_lp01 RUN_ID=trial01 bash rae/add_condition_fm_decoder/train.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mode=${1:-run}
if (( $# > 1 )) || [[ $mode != run && $mode != --list && $mode != --dry-run ]]; then
    echo 'Usage: [EXP=tag] [RUN_ID=id] [PORT=29500] bash rae/add_condition_fm_decoder/train.sh [--list|--dry-run]' >&2
    exit 2
fi

selected=${EXP:-all}
run_id=${RUN_ID:-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}
port=${PORT:-29500}
if [[ ! $run_id =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
    echo "Invalid RUN_ID: $run_id" >&2
    exit 2
fi

if [[ $mode == run ]]; then
    if [[ ${CONDA_DEFAULT_ENV:-} != sslfm ]] && command -v conda >/dev/null; then
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate sslfm
    fi
    export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
    command -v accelerate >/dev/null
    echo "RUN_ID=$run_id"
fi

matched=0
run_one() {
    local tag=$1 mean=$2 std=$3 lam=$4
    if [[ $selected != all && $selected != "$tag" ]]; then return 0; fi
    matched=1
    if [[ $mode == --list ]]; then
        # Tab-separated EXP, P_mean, P_std, lpips_lam. No header.
        printf '%s\t%s\t%s\t%s\n' "$tag" "$mean" "$std" "$lam"
        return 0
    fi
    local out="rae/add_condition_fm_decoder/$run_id/$tag"
    local -a cmd=(
        accelerate launch --multi_gpu --num_processes 8 --num_machines 1
        --machine_rank 0 --main_process_port "$port" --mixed_precision bf16
        --module rae.train_conditional_fm_decoder
        --timestamp "$out" --data_backend pil --data_path "${DATA_PATH:-./data/imagenet/images/train}"
        --dit_type JiT-XL/16 --image_size 256 --epochs 80 --save_epoch_freq 20
        --global_batch_size 1024 --warmup_epochs 5 --blr 5e-5 --ema_decay 0.9996
        --seed 0 --noise_aug_scale 0.8 --loss_type l2 --loss_space v
        --t_scheduler logit-norm --P_mean "$mean" --P_std "$std" --lpips_lam "$lam"
    )
    if [[ $lam != 0 ]]; then cmd+=(--use_lpips); fi
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ $mode == --dry-run ]]; then return 0; fi

    # Claim this experiment atomically so two workers cannot overwrite it.
    mkdir -p "exp/$(dirname "$out")"
    if ! mkdir "exp/$out"; then
        echo "Could not reserve exp/$out. Check existing files before retrying." >&2
        exit 3
    fi
    printf '%q ' "${cmd[@]}" > "exp/$out/command.sh"
    printf '\n' >> "exp/$out/command.sh"
    "${cmd[@]}"
    for epoch in 020 040 060 080; do
        if [[ ! -s "exp/$out/epoch_${epoch}.pth" ]]; then
            echo "Missing exp/$out/epoch_${epoch}.pth" >&2
            exit 4
        fi
    done
}

# The signed mean and standard deviation are in logit space.
for mean in -0.8 0.0 0.8; do
    case $mean in
        -0.8) m=m08 ;;
         0.0) m=m00 ;;
         0.8) m=p08 ;;
    esac
    for std in 0.8 1.0; do
        for lam in 0 0.1 0.5 1.0; do
            l=${lam/./}
            if [[ $lam == 0 ]]; then l=00; fi
            run_one "${m}_s${std/./}_lp${l}" "$mean" "$std" "$lam"
        done
    done
done
if (( ! matched )); then
    echo "Unknown EXP=$selected. Run with EXP=all and --list to see valid tags." >&2
    exit 2
fi
