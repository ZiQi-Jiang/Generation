#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sslfm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# Run all eight in sequence, or set EXP=H1_dir_v_m08_s08 for one 8-GPU job.
if (( $# > 0 )); then
    echo "Usage: [EXP=tag] [RUN_ID=id] [PORT=port] bash rae/train.sh" >&2
    exit 2
fi
timestamp=${RUN_ID:-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}
selected=${EXP-all}
matched=0

run_fm() {
    local tag="$1" module="$2" space="$3" scheduler="$4"
    shift 4
    if [[ "$selected" != all && "$selected" != "$tag" ]]; then
        return 0
    fi
    matched=1
    local out="rae/add_cond/${tag}_${timestamp}"
    if [[ -e "exp/$out" ]]; then
        echo "Run already exists: exp/$out" >&2
        exit 3
    fi
    echo "Starting $out"

    accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
        --num_machines 1 --machine_rank 0 --main_process_port "${PORT:-29500}" \
        --module "rae.$module" \
        --timestamp "$out" \
        --data_backend pil \
        --data_path ./data/imagenet/images/train \
        --image_size 256 \
        --epochs 20 \
        --global_batch_size 1024 \
        --dit_type JiT-XL/16 \
        --warmup_epochs 5 \
        --blr 5e-5 \
        --min_lr 2e-5 \
        --ema_decay 0.9996 \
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

# All models predict x. The x/v flag selects the space used for L2.
# Conditional baselines match the existing Direct A1 (l2_fm_n08) and B1 (l2_lpips_fm_n08).
run_fm A2_cond_x "$cond" x uniform
run_fm B2_cond_x_lp "$cond" x uniform --use_lpips

# Direct with LPIPS. B1, C1, E1 and D1 cross x/v loss with uniform/logit-normal time.
run_fm C1_dir_v_lp "$direct" v uniform --use_lpips
run_fm E1_dir_x_ln "$direct" x logit-norm --use_lpips --P_mean 0 --P_std 1

# Direct v-loss. Cross logit mean and std independently. H1 follows JiT-B/16.
run_fm D1_dir_v_ln "$direct" v logit-norm --use_lpips --P_mean 0 --P_std 1
run_fm F1_dir_v_m08_s10 "$direct" v logit-norm --use_lpips --P_mean -0.8 --P_std 1
run_fm G1_dir_v_m00_s08 "$direct" v logit-norm --use_lpips --P_mean 0 --P_std 0.8
run_fm H1_dir_v_p08_s10 "$direct" v logit-norm --use_lpips --P_mean 0.8 --P_std 1

if [[ "$matched" == 0 ]]; then
    echo "Unknown EXP '$selected'. Choose a tag from rae/train.sh." >&2
    exit 2
fi
