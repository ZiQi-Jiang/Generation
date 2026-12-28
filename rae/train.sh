#!/usr/bin/env bash
set -e

# 从 Generation 根目录运行。默认依次跑全部 14 组，也可以指定 EXP=ddtdh、decoder、fm 或某一组的名字。
if (( $# )); then echo "Usage: EXP=all bash $0"; exit 2; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sslfm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

timestamp=${RUN_ID:-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}
dir="rae/rmsnorm_decoder/$timestamp"
exp=${EXP:-all}
data_path=${DATA_PATH:-./data/imagenet/images/train}

# 1. RAE diffusion: noise -> z
# if [[ $exp == all || $exp == rae || $exp == ddtdh ]]; then
#     mkdir -p "exp/$dir"
#     mkdir "exp/$dir/ddtdh"
#     accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
#         --module rae.train_ddtdh \
#         --timestamp "$dir/ddtdh" \
#         --data_backend pil --data_path "$data_path" --image_size 256 \
#         --dit_type DDTDH-XL --z_norm rmsnorm \
#         --epochs 20 --global_batch_size 1024 \
#         --blr 5e-5 --warmup_epochs 0 --ema_decay 0.9995 \
#         --P_mean -1.935600505 --P_std 1.0 \
#         --drop_class 0.1 --seed 42
# fi

# # 2. RAE decoder: z -> x, L1 + LPIPS + GAN
# if [[ $exp == all || $exp == rae || $exp == decoder ]]; then
#     mkdir -p "exp/$dir"
#     mkdir "exp/$dir/decoder"
#     accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
#         --module rae.train_rae_decoder \
#         --timestamp "$dir/decoder" \
#         --data_backend pil --data_path "$data_path" --image_size 256 \
#         --dit_type Decoder-XL/16 --z_norm rmsnorm \
#         --epochs 16 --global_batch_size 512 \
#         --blr 2e-4 --min_lr 2e-5 --warmup_epochs 1 --ema_decay 0.9978 \
#         --noise_aug_scale 0.8 --seed 0
# fi

# 3. Direct FM decoder: z -> x, JiT-XL/16, x-pred + v-loss
run_fm() {
    local name=$1
    shift
    if [[ $exp != all && $exp != fm && $exp != "$name" ]]; then return 0; fi

    mkdir -p "exp/$dir"
    mkdir "exp/$dir/$name"
    accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
        --module rae.train_fm_decoder \
        --timestamp "$dir/$name" \
        --data_backend pil --data_path "$data_path" --image_size 256 \
        --dit_type JiT-XL/16 --z_norm rmsnorm --fm_type fm \
        --epochs 80 --global_batch_size 1024 --save_epoch_freq 20 \
        --blr 5e-5 --min_lr 1e-5 --warmup_epochs 1 --ema_decay 0.9996 \
        --loss_type l2 --loss_space v \
        --t_scheduler logit-norm --P_std 1.0 \
        --drop_class 1.0 --seed 0 \
        "$@"
}

# on noise_aug_scale
for P_mean in -2.0 0.0 2.0; do
    for lpips_lam in 0.0 0.1 ; do
        for noise_aug_scale in 0; do

            name="fm_p${P_mean}_lp${lpips_lam}_n${noise_aug_scale}"

            lpips_flag=""
            if [[ $lpips_lam != 0.0 ]]; then
                lpips_flag="--use_lpips"
            fi

            run_fm "$name" \
                --P_mean "$P_mean" \
                --lpips_lam "$lpips_lam" \
                --noise_aug_scale "$noise_aug_scale" \
                $lpips_flag

        done
    done
done