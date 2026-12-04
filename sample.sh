

#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sslfm

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# cfg_min=0.1
# cfg_max_list=(0.9 0.95 1.0)
# cfg_scale_list=(1.0 1.5 2.0 2.4 2.7 3.0)
# for cfg_scale in "${cfg_scale_list[@]}";do
#     for cfg_max in "${cfg_max_list[@]}";do
#         if [[ "$cfg_scale" == "1.0" && "$cfg_max" != "1.0" ]]; then
#             continue
#         fi
#         accelerate launch --multi_gpu --num_processes 8  --mixed_precision bf16 \
#         stage_01/sample_pit2.py \
#         --exp dino_feature_usage/pixeldit2/20261126_060541 \
#         --epoch 200 \
#         --num_samples 50_000 \
#         --sample_steps 50 \
#         --batch_size 64 \
#         --sample_seed 0 \
#         --t_eps 0.05 \
#         --cfg_scale $cfg_scale \
#         --cfg_min $cfg_min \
#         --cfg_max $cfg_max 
#     done
# done
# for epoch in 40 80 120 160 200; 
# do

# for exp in \
#     jit/20261116_040804 \
#     jit_repa/20261116_233214 \
#     jit_sra/20261116_224116 \
#     jit_dino/20261116_232659
# do
#     echo "Evaluating: $exp, epoch $epoch"
#     accelerate launch \
#         --multi_gpu \
#         --num_processes 8 \
#         --mixed_precision bf16 \
#         stage_01/sample_jit.py \
#         --exp "$exp" \
#         --epoch "$epoch" \
#         --num_samples 10000 \
#         --sample_steps 50 \
#         --batch_size 64 \
#         --sample_seed 0 \
#         --cfg_scale 1.0 \
#         --t_eps 0.05
#     done
# done

