############ This stage: Explo


#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate sslfm
conda activate sslfm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

timestamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
timestamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
for run in 'baseline:none' 'anchor:z-x1' 'midpoint:z-(x1+x0)/2'; do

    accelerate launch --mixed_precision=bf16 --multi_gpu --num_processes 8 \
        --module coflow.train_jit \
        --timestamp "coflow/${run%%:*}/${timestamp}" \
        --data_backend dali \
        --drop_class 0.1 \
        --data_path ./data/imagenet/images/train \
        --image_size 256 \
        --dit_type 'JiT-B/16' \
        --epochs 200 \
        --dino_type official_dinov2 \
        --coflow_anchor "${run#*:}" \
        --coflow_pred v \
        --coflow_lam 1

done
# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_dino_as_input.py \
#   --dit_type 'JiT-XL/14_no_incontext' \
#   --timestamp explore_dino_as_input/1.0_1.0/"$timestamp" \
#   --dino_t_min 1.0 \
#   --dino_t_max 1.0 \
#   --image_size 224 \
#   --dino_type 'official_dinov2' \
#   --epochs 80 \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train \

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_dino_as_input.py \
#   --dit_type 'JiT-XL/14_no_incontext' \
#   --timestamp explore_dino_as_input/0.9_1.0/"$timestamp" \
#   --dino_t_min 0.9 \
#   --dino_t_max 1.0 \
#   --image_size 224 \
#   --dino_type 'official_dinov2' \
#   --epochs 80 \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train \

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_dino_as_input.py \
#   --dit_type 'JiT-XL/14_no_incontext' \
#   --timestamp explore_dino_as_input/0.0_0.1/"$timestamp" \
#   --dino_t_min 0.0 \
#   --dino_t_max 0.1 \
#   --image_size 224 \
#   --dino_type 'official_dinov2' \
#   --epochs 80 \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train \


#   accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_dino_as_input.py \
#   --dit_type 'JiT-XL/14_no_incontext' \
#   --timestamp explore_dino_as_input/0.45_0.55/"$timestamp" \
#   --dino_t_min 0.45 \
#   --dino_t_max 0.55 \
#   --image_size 224 \
#   --dino_type 'official_dinov2' \
#   --epochs 80 \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train \

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_dino_as_input.py \
#   --dit_type 'JiT-XL/14_no_incontext' \
#   --timestamp explore_dino_as_input/0.0_1.0/"$timestamp" \
#   --dino_t_min 0.0 \
#   --dino_t_max 1.0 \
#   --image_size 224 \
#   --dino_type 'official_dinov2' \
#   --epochs 80 \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train \

# accelerate launch \
#   --multi_gpu \
#   --num_processes 8 \
#   --mixed_precision bf16 \
#   epg/train_epg.py \
#   --epochs 240 \
#   --rcm_checkpoint ./data/official_ckpts/rcm_b_16.pth \
#   --dit_type 'EPG-B/16' \
#   --data_backend dali \
#   --blr 2.5e-5


# accelerate launch \
#   --multi_gpu \
#   --num_processes 8 \
#   --mixed_precision bf16 \
#   epg/train_epg.py \
#   --epochs 80 \
#   --rcm_checkpoint ./data/official_ckpts/rcm_b_16.pth \
#   --dit_type 'EPG-XL/16' \
#   --data_backend dali \
#   --blr 2.5e-5

# #our rcm
# accelerate launch \
#   --multi_gpu \
#   --num_processes 8 \
#   --mixed_precision bf16 \
#   epg/train_epg.py \
#   --epochs 240 \
#   --rcm_checkpoint ./exp/epg/rcm/20261129_070657/epoch_500.pth \
#   --dit_type 'EPG-B/16' \
#   --data_backend dali \
#   --blr 2.5e-5


# accelerate launch \
#   --multi_gpu \
#   --num_processes 8 \
#   --mixed_precision bf16 \
#   epg/train_epg.py \
#   --epochs 80 \
#   --rcm_checkpoint ./exp/epg/rcm/20261129_070657/epoch_500.pth \
#   --dit_type 'EPG-XL/16' \
#   --data_backend dali \
#   --blr 2.5e-5

# Part1: explore the influence of time interval of REPA in JiT
# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_jit_repa_time_interval.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp jit_repa_time_interval/0.3_1.0/"$timestamp" \
#   --repa_t_min 0.3 \
#   --repa_t_max 1.0 \
#   --dino_type 'official_dinov2' \
#   --epochs 200 \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \


# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_jit.py \
#   --dit_type 'JiT-XL/16' \
#   --timestamp jit/"$timestamp" \
#   --epochs 80 \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \

  

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_jit_repa_time_interval.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp jit_repa_time_interval/0_0/"$timestamp" \
#   --repa_t_min 0 \
#   --repa_t_max 0 \
#   --dino_type 'official_dinov2' \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \

#   accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_jit_repa_time_interval.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp jit_repa_time_interval/0.0_0.5/"$timestamp" \
#   --repa_t_min 0.0 \
#   --repa_t_max 0.5 \
#   --dino_type 'official_dinov2' \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \

#   accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_jit_repa_time_interval.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp jit_repa_time_interval/0.5_1.0/"$timestamp" \
#   --repa_t_min 0.5 \
#   --repa_t_max 1.0 \
#   --dino_type 'official_dinov2' \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \


# # Part 2: Reproduce PixelDiT2
# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/reproduce_pit2.py \
#   --dit_type 'PiT2-B/16' \
#   --dino_image_size 256 \
#   --timestamp reproduce_pit2/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \
#   --use_dino_type 'pixeldit2' \
#   --warmup_epochs 5 


# #Part 3: Reproduce RCM in EPG
# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   epg/train_rcm.py \
#   --epochs 600 \
#   --dit_type 'RCM-B/16' \
#   --blr 5e-5 \
#   --data_backend dali \
# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_dino_feature_usage.py \
#   --dit_type 'PiT2-B/16' \
#   --dino_image_size 256 \
#   --timestamp dino_feature_usage/pixeldit2/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \
#   --use_dino_type 'pixeldit2'

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_dino_feature_usage.py \
#   --dit_type 'PiT2-B/16' \
#   --dino_image_size 256 \
#   --timestamp dino_feature_usage/input/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \
#   --use_dino_type 'input'

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/explore_dino_feature_usage.py \
#   --dit_type 'PiT2-B/16' \
#   --dino_image_size 256 \
#   --timestamp dino_feature_usage/residual/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \
#   --use_dino_type 'residual'





# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_pit.py \
#   --dit_type 'PiT-XL/16' \
#   --dino_image_size 256 \
#   --timestamp pixeldit/uncond/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_lightningdit.py \
#   --dit_type 'SiT-B/2' \
#   --timestamp lightningdit/cond/"$timestamp" \
#   --epochs "$epochs" \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \
#   --use_latent


# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_lightningdit.py \
#   --dit_type 'SiT-B/2' \
#   --timestamp lightningdit/uncond/"$timestamp" \
#   --epochs "$epochs" \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train \
#   --use_latent

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_pit.py \
#   --dit_type 'myPiT-B/16' \
#   --dino_image_size 256 \
#   --timestamp pixeldit/cond/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_pit.py \
#   --dit_type 'myPiT-B/16' \
#   --dino_image_size 256 \
#   --timestamp pixeldit/uncond/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_ddt.py \
#   --dit_type 'myDDT-B/16' \
#   --dino_image_size 256 \
#   --timestamp ddt/cond/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_ddt.py \
#   --dit_type 'DDT-B/16' \
#   --dino_image_size 256 \
#   --timestamp ddt/uncond/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train


# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/simple_jit_dino_v2.py \
#   --dit_type 'JiT-B/16' \
#   --dino_image_size 256 \
#   --timestamp simple_jit_dino_v2/cond/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/simple_jit_dino_v2.py \
#   --dit_type 'JiT-B/16' \
#   --dino_image_size 256 \
#   --timestamp simple_jit_dino_v2/cond_res/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train \
#   --dino_residual

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/simple_jit_dino_v2.py \
#   --dit_type 'JiT-B/16' \
#   --dino_image_size 256 \
#   --timestamp simple_jit_dino_v2/uncond/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/simple_jit_dino_v2.py \
#   --dit_type 'JiT-B/16' \
#   --dino_image_size 256 \
#   --timestamp simple_jit_dino_v2/uncond_res/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train \
#   --dino_residual

# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/simple_jit_dino_v1.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp simple_jit_dino_v1/cond/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train


# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_02/simple_jit_dino_v1.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp simple_jit_dino_v1/uncond/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 1.0 \
#   --data_path ./data/imagenet/images/train


# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_jit_dino.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp jit_dino/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train


# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_jit_repa.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp jit_repa/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train


# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#   stage_01/train_jit_sra.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp jit_sra/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train


# accelerate launch  --mixed_precision=bf16 --multi_gpu --num_processes 8\
#    stage_01/train_jit_selfflow.py \
#   --dit_type 'JiT-B/16' \
#   --timestamp jit_selfflow/"$timestamp" \
#   --epochs "$epochs" \
#   --data_backend dali \
#   --drop_class 0.1 \
#   --data_path ./data/imagenet/images/train
