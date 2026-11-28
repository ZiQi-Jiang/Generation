import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
from config import DefaultConfig, SimpleLogger
from copy import deepcopy
from torchvision.transforms import Compose, Lambda, RandomHorizontalFlip, ToTensor, PILToTensor, Normalize
from torchvision.datasets import ImageFolder
import torch.utils.data as tud
from time import time
from einops import rearrange
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed, broadcast_object_list
from models.jit_clean import JiT_models
from PIL import Image
import numpy as np
from models.dino_vit import ViT
from stage_01.train_dino import dino_loss as compute_dino_loss
from datasets.dali_loader import JitDaliLoader
import timm
import argparse
@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
        
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)

def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    w,h = pil_image.size
    crop_x = (w - image_size) // 2
    crop_y = (h - image_size) // 2
    # return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])
    return pil_image.crop((crop_x, crop_y, crop_x+image_size, crop_y+image_size))

def main(cfg):
    # set up config
    dataloader_config = DataLoaderConfiguration(non_blocking=True)
    accelerator = Accelerator(mixed_precision="bf16", dataloader_config=dataloader_config)
    
    timestamp_list = [cfg.timestamp]
    broadcast_object_list(timestamp_list, from_process=0)
    cfg.timestamp = timestamp_list[0]
    cfg.results_dir = f'./exp/{cfg.timestamp}/'
    cfg.local_batch_size = cfg.global_batch_size // accelerator.num_processes
    set_seed(cfg.seed, device_specific=True)
    # for acceleration

    torch.set_float32_matmul_precision('high') 
    torch.backends.cudnn.benchmark = True
    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.optimize_ddp = False
    # set up logger
    if accelerator.is_main_process:
        os.makedirs(cfg.results_dir, exist_ok=True)
        cfg.save()
        logger = SimpleLogger(os.path.join(cfg.results_dir, "log.txt"))
        sys.stdout, sys.stderr = logger, logger

    accelerator.print(cfg)

    # prepare data
    # Normalize is different for vae and dino. So we move it to the training loop.

    dataset = ImageFolder(cfg.data_path)
    assert cfg.data_backend == 'dali'

    from datasets.dali_loader import JitDaliLoader
    dataloader = JitDaliLoader(dataset, cfg, accelerator)

    # TODO: proj_drop 
    jit_model = JiT_models[cfg.dit_type](input_size=cfg.image_size, in_channels=3, num_classes=cfg.num_classes, mlp_ratio=4)
    jit_ema = deepcopy(jit_model).to(accelerator.device)
    for param in jit_ema.parameters():
        param.requires_grad_(False)
    if cfg.dino_type == 'vit_s_16':
        dino_model = ViT(img_size=cfg.dino_image_size, patch_size=16, num_classes=0, dim=384, depth=12, num_heads=6, mlp_ratio=4, drop_path_rate=0.1, qkv_bias=True, qk_norm=False)      
        dino_model.head = nn.Identity()
        weights = torch.load('data/official_ckpts/dino_vits16.pt', map_location='cpu',weights_only=True,)
        weights = {key.replace('patch_embed.proj', 'patch_emb.conv').replace('mlp.', 'ffn.'): value for key, value in weights.items()}
        dino_model.load_state_dict(weights, strict=True)
        dino_model = dino_model.eval().requires_grad_(False).to(accelerator.device)
    if cfg.dino_type == 'official_dinov2':
        with accelerator.main_process_first():
            dino_model = torch.hub.load('facebookresearch/dinov2', f'dinov2_vitb14')
        del dino_model.head
        patch_resolution = 16 * (cfg.image_size // 256)
        dino_model.pos_embed.data = timm.layers.pos_embed.resample_abs_pos_embed(
                dino_model.pos_embed.data, [patch_resolution, patch_resolution],
            )
        dino_model.head = torch.nn.Identity()
        dino_model = dino_model.to(accelerator.device)
        dino_model.eval().requires_grad_(False)
    # TODO: This is only for JiT-B/16 and DION-S/16
    repa_projector = nn.Sequential( nn.Linear(jit_model.hidden_size, 2048), nn.SiLU(), nn.Linear(2048, 2048), nn.SiLU(), nn.Linear(2048, dino_model.embed_dim),)
    # accelerator.register_for_checkpointing(ema) # By default, Accelerator doesn't save EMA, so register it. 
    hook_cache = []
    def save_feature(module, inputs, output):
        hook_cache.append(output)
    jit_model.blocks[cfg.reg_depth - 1].register_forward_hook(save_feature)
    # optimizer
    # effective_bs = cfg.local_batch_size * accelerator.num_processes
    jit_lr = cfg.blr * cfg.global_batch_size / 256

    accelerator.print(f'JiT learning rate: {jit_lr}')

    jit_optimizer = torch.optim.AdamW(list(jit_model.parameters()) + list(repa_projector.parameters()), lr=jit_lr, betas=(0.9, 0.95), weight_decay=0)


    # model = torch.compile(model)
    if cfg.data_backend == 'pil':
        dataloader = accelerator.prepare(dataloader)
    
    # linear warmup, then constant
    # warmup_steps = cfg.warmup_epochs * len(dataloader)
    # lr_lambda = lambda cur_step : cur_step / warmup_steps if cur_step < warmup_steps else 1.0 
    # scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=lr_lambda)
    mean = torch.tensor([0.485, 0.456, 0.406], device=accelerator.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=accelerator.device).view(1, 3, 1, 1)

    total_steps, warmup_steps = cfg.epochs * len(dataloader), cfg.warmup_epochs * len(dataloader)
    jit_model, repa_projector, jit_optimizer = accelerator.prepare( jit_model,  repa_projector, jit_optimizer)
    accelerator.print(f"Num proccess: {accelerator.num_processes}; Mixed precision: {accelerator.mixed_precision}")
    accelerator.print(f"Dataset size: {len(dataset)} images")

    # num_params = sum(p.numel() for p in model.parameters())
    num_params_jit, num_params_dino = sum(p.numel() for p in jit_model.parameters() if p.requires_grad), sum(p.numel() for p in dino_model.parameters() if p.requires_grad)
    accelerator.print(f"Model {cfg.dit_type} has trainable {num_params_jit/1e6:.6f} M parameters;")
    accelerator.print(f"Parameter dtypes: {next(jit_model.parameters()).dtype}")

    # start training
    update_ema(jit_ema, accelerator.unwrap_model(jit_model), decay=0)  # Initialize EMA with the same weights as the model

    jit_model.train()
    repa_projector.train()
    jit_ema.eval()
    
    start_epoch,train_steps, log_steps, running_jit_loss, running_dino_loss,  running_reg_loss, running_fm_loss = 1,0,0,0,0,0,0,
    train_start_time = time()

    for epoch in range(start_epoch, cfg.epochs+1):
        accelerator.print(f"[Exp Id: {cfg.timestamp}] | Start Epoch {epoch}/{cfg.epochs}...")
        for images, y in dataloader:
            #scheduler:
            if train_steps < warmup_steps:
                jit_lr_now = jit_lr * train_steps / (warmup_steps -1)
            else:
                jit_lr_now = jit_lr
            
            for group in jit_optimizer.param_groups:
                group['lr'] = jit_lr_now


            # JiT
            clean_x = images # jit input
            clean_x = clean_x.to(accelerator.device, non_blocking=True).to(torch.float32).div_(255)

            with accelerator.autocast():
                with torch.no_grad():
                    if cfg.dino_type == 'official_dinov2':
                        repa_x1 = (clean_x - mean) / std
                        repa_x1 = F.interpolate(repa_x1, 224*(cfg.image_size//256), mode='bicubic')
                        target = dino_model.forward_features(repa_x1)['x_norm_patchtokens'] #(B, 256, 768)
                    if cfg.dino_type == 'vit_s_16':
                        teacher_tokens = dino_model.forward_feature( (clean_x - mean) / std) # TODO: Can we directly use 2*clean -1 ==> the same as JiT.
                        target = dino_model.norm(teacher_tokens[:, 1:]) #[B, 256, dim]

            x1 = 2.0 * clean_x - 1.0  
            # dropout labels, here we use constant dropout ratio as 0.1
            drop_ids = torch.rand(y.shape[0], device=y.device) < cfg.drop_class
            y =  torch.where(drop_ids, cfg.num_classes, y)

            with accelerator.autocast():
                # logit-normal time sampling
                # z = torch.randn(x1.shape[0], device=x1.device) * cfg.P_std + cfg.P_mean
                # t = torch.sigmoid(z)
                t = torch.rand((x1.shape[0],)).to(accelerator.device) # [B_local, ]
                t_mask = (( t >= cfg.repa_t_min) & (t <= cfg.repa_t_max)).float() #[B]
                t= rearrange(t, 'b -> b 1 1 1')

                # flow matching:predict x0, regress v.
                x0 = torch.randn_like(x1) * cfg.noise_scale
                xt = x0 * (1 - t) + x1 * t
                v_target = (x1 - xt) / (1-t).clamp_min(0.05)

                x1_pred = jit_model(xt, t.flatten(), y)
                v_pred = (x1_pred - xt) / (1 - t).clamp_min(0.05)
                fm_loss = (v_target - v_pred)**2 # (B, C, H, W)
                fm_loss = fm_loss.mean(dim=[1,2,3]).mean()

                if cfg.repa_t_min == 0 and cfg.repa_t_max == 0: #No REPA
                    hook_cache.clear()
                    reg_loss = torch.zeros_like(fm_loss)
                else:
                    h = repa_projector(hook_cache.pop())
                    reg_loss =  - ( F.normalize(target, dim=-1) * F.normalize(h, dim=-1)).sum(dim=-1).mean(dim=-1) #[B]
                    repa_count = accelerator.reduce(t_mask.sum(), reduction='sum')
                    reg_loss = (reg_loss*t_mask).sum() * accelerator.num_processes/ repa_count.clamp_min(1)
                jit_loss = fm_loss + cfg.reg_lam * reg_loss


            jit_optimizer.zero_grad()
            accelerator.backward(jit_loss)
            jit_optimizer.step()
            train_steps += 1
            update_ema(jit_ema, accelerator.unwrap_model(jit_model), decay=cfg.ema_decay)
            log_steps += 1
            running_fm_loss += fm_loss.detach()
            running_reg_loss += reg_loss.detach()
            running_jit_loss += jit_loss.detach()  # only compare the standard FM loss.
            if train_steps % cfg.log_step_freq == 0 :
                avg_fm_loss = running_fm_loss / log_steps
                avg_reg_loss = running_reg_loss / log_steps
                avg_jit_loss = running_jit_loss / log_steps
                avg_dino_loss = running_dino_loss / log_steps
                elapsed = time() - train_start_time
                accelerator.print(
                    f"Step {train_steps}, FM Loss: {avg_fm_loss:.4f}, Reg Loss:{avg_reg_loss:.4f}, Jit Loss:{avg_jit_loss:.4f}, Avg_sample_t:{t.mean().item():.4f} " +
                    f"Elapsed: {elapsed:.1f}s",
                    
                    flush=True,
                )
                running_reg_loss, running_fm_loss, running_dino_loss, running_jit_loss = 0,0,0,0
                log_steps = 0
    
        if epoch % cfg.save_epoch_freq == 0 or epoch == cfg.epochs:
            accelerator.wait_for_everyone()
            
            to_save = {
                "jit_model": accelerator.unwrap_model(jit_model).state_dict(),
                "jit_ema": jit_ema.state_dict(),
                "epoch": epoch,
                "args": cfg,
            }

            checkpoint_path = os.path.join(cfg.results_dir, f"epoch_{epoch:03d}.pth")
            if accelerator.is_main_process:
                torch.save(to_save, checkpoint_path)
            # accelerator.save_state(checkpoint_path)
            accelerator.print(f"✅ Saved checkpoint at: {checkpoint_path}")
            # sample_args = SimpleNamespace(num_samples=50_000, batch_size=64, sample_steps=50, cfg_scale=1.0, cfg_min=0.1, cfg_max=1.0, t_eps=0.05)
            # sample_dir = os.path.join(cfg.results_dir, f"fid_{epoch:03d}")
            # if accelerator.is_main_process:
            #     os.makedirs(os.path.join(sample_dir, "images", exist_ok=True))
            # accelerator.wait_for_everyone()
            # with torch.random.fork_rng(devices=[accelerator.device.index]):
            #     torch.cuda.manual_seed(accelerator.process_index)
            #     sample(ema, accelerator, sample_dir, sample_args, cfg)
            #     if accelerator.is_main_process:
            #         metrics = torch_fidelity.calculate_metrics(input1=os.path.join(sample_dir, 'images'), input2=None, fid_statistics_file=(f'./data/jit_in{cfg.image_size}_stats.npz'), cuda=True, isc=True, kid=False, prc=False, verbose=False)
            #         accelerator.print(f'Epoch {epoch}, FID: {metrics['frechet_inception_distance']:.4f},I S: {metrics['inception_score_mean']:.4f}')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--repa_t_min', type=float, default=0.0)
    parser.add_argument('--repa_t_max', type=float, default=1.0)
    args, remaining_args = parser.parse_known_args()
    cfg = DefaultConfig()
    cfg.parse_args(remaining_args) 
    cfg.repa_t_min = args.repa_t_min
    cfg.repa_t_max = args.repa_t_max
    main(cfg)


#  accelerate launch --num_processes=3 train.py --batch_size 64  --epochs 500 --num_classes 10 --seed 0 --dit_type 'SiT-S/2' --flow_type 'standard';