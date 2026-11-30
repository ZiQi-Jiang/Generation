import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import copy
import os
from torchvision.transforms import Compose, Lambda, RandomHorizontalFlip, ToTensor, PILToTensor, Normalize
import torch.utils.data as tud
from config import DefaultConfig, SimpleLogger
from torchvision.datasets import ImageFolder
import torch.utils.data as tud
from time import time
from einops import rearrange
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed, broadcast_object_list
from models.epg import EPG_models as models_dict
import numpy as np
from PIL import Image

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

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
        
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)


def main(cfg):
    # set up config
    dataloader_config = DataLoaderConfiguration(non_blocking=True)
    accelerator = Accelerator(mixed_precision="bf16", dataloader_config=dataloader_config)
    
  
    timestamp_list = [cfg.timestamp]
    broadcast_object_list(timestamp_list, from_process=0)
    cfg.timestamp = timestamp_list[0]
    cfg.results_dir = f'./exp/epg/epg_{cfg.timestamp}/'
    cfg.local_batch_size = cfg.global_batch_size // accelerator.num_processes
    set_seed(cfg.seed, device_specific=True)

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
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
    if cfg.data_backend == 'pil':
        dataset.transform = Compose([
            Lambda(lambda pil_image: center_crop_arr(pil_image, cfg.image_size)),
            RandomHorizontalFlip(),
            # ToTensor(), 
            PILToTensor(), # Faster than ToTensor
            # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
    
        dataloader = tud.DataLoader(dataset, batch_size=cfg.local_batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    else: # DALI
        from datasets.dali_loader import JitDaliLoader
        dataloader = JitDaliLoader(dataset, cfg, accelerator)

    model = models_dict[cfg.epg_type](img_size=cfg.image_size, qkv_bias=False, qk_norm=False, drop_path_rate=0.0)
    if accelerator.num_processes > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    
    weights = torch.load(cfg.rcm_checkpoint, map_location='cpu', weights_only=False)
    weights = weights['stu'] if 'stu' in weights else weights
    weights = { k.replace('patch_embed.proj.', 'patch_emb.conv.').replace('.mlp.', '.ffn.'): v for k, v in weights.items()
                if not k.startswith(('projection_head.', 'head.'))}
    model.rcm_encoder.load_state_dict(weights, strict=True)  
    ema = copy.deepcopy(model).to(accelerator.device).requires_grad_(False)
    # accelerator.register_for_checkpointing(ema) # By default, Accelerator doesn't save EMA, so register it. 
    
    # optimizer
    lr = cfg.blr * cfg.global_batch_size / 256
    accelerator.print(f'Actual learning rate:{lr}')


    groups = [
        {'params': [p for n,p in model.named_parameters() if n not in model.no_weight_decay()], 'weight_decay': cfg.weight_decay},
        {'params': [p for n,p in model.named_parameters() if n     in model.no_weight_decay()], 'weight_decay': 0.0}
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))
    accelerator.print(optimizer)

    # model = torch.compile(model)
    model, optimizer= accelerator.prepare(model,  optimizer)
    if cfg.data_backend == 'pil':
        dataloader = accelerator.prepare(dataloader)
    cosine_value = lambda start,end, step, total_steps: end + 0.5 * (start-end) * (1 + np.cos(np.pi*step/total_steps))
    # total_steps, warmup_steps = cfg.epochs * len(dataloader), cfg.warmup_steps
    total_steps, warmup_steps =  1_000_000, cfg.warmup_steps
    accelerator.print(f"Num proccess: {accelerator.num_processes}; Mixed precision: {accelerator.mixed_precision}")
    accelerator.print(f"Dataset size: {len(dataset)} images")

    # num_params = sum(p.numel() for p in model.parameters())
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad) 
    accelerator.print(f"Model {cfg.epg_type} has trainable {num_params/1e6:.6f} M parameters.")
    accelerator.print(
        f"Parameter dtypes -> model: {next(model.parameters()).dtype}"
    )

    # start training
    update_ema(ema, accelerator.unwrap_model(model), decay=0)  # Initialize EMA with the same weights as the model


    model.train() # important, train(). => class dropout.
    ema.eval()
    start_epoch,train_steps, log_steps, running_loss, running_reg_loss, running_edm_loss = 1,0,0,0,0,0
    train_start_time = time()
    mean = torch.tensor([0.485, 0.456, 0.406], device=accelerator.device).view(1,3,1,1)
    std = torch.tensor([0.458, 0.448, 0.450], device=accelerator.device).view(1,3,1,1)
    ramp = torch.arange(1280, device=accelerator.device) / 1279 # discrte into 1280 steps
    sigma_grid = ( 80**(1/7) + ramp * (0.002**(1/7) - 80**(1/7)))**7 # EDM, eq 5, discrete sigma value
    for epoch in range(start_epoch, cfg.epochs+1):
        accelerator.print(f"[Exp Id: {cfg.timestamp}] | Start Epoch {epoch}/{cfg.epochs}...")

        for image, y in dataloader:
            #scheduler:
            if train_steps < warmup_steps:
                lr_now = lr * train_steps / warmup_steps 
            else:
                lr_now = cosine_value(lr, cfg.min_lr, train_steps-warmup_steps, total_steps-warmup_steps) # dino
                # lr_now = lr
            for group in optimizer.param_groups:
                group['lr'] = lr_now
            # x1: (B,C,H,W)
            # y: (B,)
            
            # 1. scale x to [-1, 1]
            image = image.to(accelerator.device, non_blocking=True).to(torch.float32).div_(255)
            # image = 2.0 * image - 1.0  
            image = (image - mean) / std

            # dropout labels, here we use constant dropout ratio as 0.1
            drop_ids = torch.rand(y.shape[0], device=y.device) < cfg.drop_class
            y =  torch.where(drop_ids, cfg.num_classes, y)
            with accelerator.autocast():
                # logit-normal time sampling
                z = torch.randn(image.shape[0], device=image.device) * cfg.P_std + cfg.P_mean
                sigma = torch.exp(z) # 

                index = (sigma[:,None] - sigma_grid[None,:]).abs().argmin(dim=-1) # find the nearest sigma i
                sigma_base = sigma_grid[index] #[B,]
                sigma_next = ( 80**(1/7) + (index+1)/1279 * (0.002**(1/7) - 80**(1/7)))**7
                sigma = sigma_base * (cfg.image_size / 64)
                sigma_image = rearrange(sigma, 'b -> b 1 1 1')
                c_in = (sigma_image.square() + 0.5**2).rsqrt() # same as EDM
                x = image + torch.randn_like(image) * sigma_image
                prediction = model(c_in * x, 1000 * 1/4 * sigma.log(), y) # c_noise is diffierent
                edm_loss =   ((prediction - image).square().mean(dim=(1, 2, 3)) / (sigma_base - sigma_next)).mean()
                
                #My Reproduce: Preconditioning according to Table 1 in EDM
                # def preconditioning(sigma, sigma_data=0.5): 
                #     c_in = 1 / torch.sqrt(sigma**2 + sigma_data**2)
                #     c_out = sigma * sigma_data / torch.sqrt(sigma**2 + sigma_data**2)
                #     c_skip = sigma_data**2 / (sigma**2 + sigma_data**2)
                #     c_noise = 1/4 * torch.log(sigma)
                #     lam = (sigma**2 + sigma_data**2)/ (sigma_data*sigma)**2
                #     return c_in, c_out, c_skip, c_noise, lam
                
                # c_in, c_out, c_skip, c_noise, lam = preconditioning(sigma)
                # noise = torch.randn_like(image) * sigma
                # x = image + noise
                # F_theta = model(c_in * x, c_noise, y)
                # D_theta = c_skip * x + c_out * F_theta # (B, C, H, W)

                # edm_loss = (D_theta - image)**2. # (B, C, H, W)
                # edm_loss = (edm_loss.mean(dim=[1,2,3]) * lam).mean()

                loss = edm_loss 

            optimizer.zero_grad()
            accelerator.backward(loss)
            if train_steps >= warmup_steps: 
                accelerator.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            train_steps += 1
            update_ema(ema, accelerator.unwrap_model(model), decay=cfg.ema_decay)
            log_steps += 1
            running_edm_loss += edm_loss.detach()
            # running_reg_loss += reg_loss.detach()
            running_loss += loss.detach()  # only compare the standard FM loss.
            if train_steps % cfg.log_step_freq == 0 :
                running_loss = accelerator.reduce(running_loss.detach(), reduction="mean")
                running_edm_loss = accelerator.reduce(running_edm_loss.detach(), reduction="mean")
                avg_loss = running_loss / log_steps
                avg_edm_loss = running_edm_loss / log_steps
                elapsed = time() - train_start_time
                accelerator.print(
                    f"Step {train_steps}, Avg Loss: {avg_loss:.4f}, Avg FM Loss:{avg_edm_loss:.4f}, Avg_sample_sigma:{sigma.mean().item():.4f} " +
                    f"Elapsed: {elapsed:.1f}s",
                    
                    flush=True,
                )
                running_loss = 0
                running_edm_loss = 0
                log_steps = 0
    
        if epoch % cfg.save_epoch_freq == 0 or epoch == cfg.epochs:
            accelerator.wait_for_everyone()
            
            to_save = {
                "model": accelerator.unwrap_model(model).state_dict(),
                "ema": ema.state_dict(),
                "epoch": epoch,
                "args": cfg,
            }

            checkpoint_path = os.path.join(cfg.results_dir, f"epoch_{epoch:03d}.pth")
            if accelerator.is_main_process:
                torch.save(to_save, checkpoint_path)
            # accelerator.save_state(checkpoint_path)
            accelerator.print(f"✅ Saved checkpoint at: {checkpoint_path}")
            
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--rcm_checkpoint', required=True)
    local_args, remaining_args = parser.parse_known_args()
    cfg = DefaultConfig()
    ############################################## for training RCM ###########
    cfg.parse_args(remaining_args) 
    cfg.warmup_steps = 10000
    cfg.warmup_epochs = -1
    cfg.ema_decay = 0.9999

    cfg.image_size = 256
    cfg.global_crops_scale = (0.08, 1.0)
    cfg.weight_decay = 0.01
    cfg.min_lr = 0.0
    cfg.seed = 1234
    cfg.epg_type = cfg.dit_type
    cfg.P_mean = -1.2
    cfg.P_std = 1.6
    cfg.rcm_checkpoint = local_args.rcm_checkpoint
    #############################################################################
    main(cfg)


#  accelerate launch --num_processes=3 train.py --batch_size 64  --epochs 500 --num_classes 10 --seed 0 --model_type 'SiT-S/2' --flow_type 'standard';