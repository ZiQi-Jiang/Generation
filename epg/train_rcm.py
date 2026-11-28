import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import copy
import os
import torch.utils.data as tud
from config import DefaultConfig, SimpleLogger
from torchvision.datasets import ImageFolder
import torch.utils.data as tud
from time import time
from einops import rearrange
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed, broadcast_object_list
# from models.dino_vit import ViT
from models.rcm import RCM_models as models_dict
import numpy as np
from datasets.utils import RCMCropAugmentation
import math
import torch.distributed as dist

def rcm_forward(model, images, sigma):
    c_in = 1 / (sigma.square() + 0.5**2).sqrt()
    images = images * c_in[:,None,None,None]
    return model(images, 250*sigma.log())

def sample_noise_levels(images, step, total_steps, accelerator):
    interval = math.ceil(total_steps / math.log2(math.ceil(1280 / 20) + 1))
    num_scales = int(min(20 * 2 ** math.ceil(step/interval),1280)+1)
    index = torch.randint(num_scales-1, (1,), device=images.device)
    if accelerator.num_processes > 1:
        dist.broadcast(index, src=0)
    index = index.expand(images.shape[0])

    def get_sigma(i):
        sigma = (80**(1/7) + i / (num_scales-1) * (0.002**(1/7) - 80**(1/7)))**7
        return sigma * (images.shape[-2] / 64)

    sigma = get_sigma(index)
    sigma_next = get_sigma(index+1)
    sigma_min = get_sigma(torch.full_like(index, num_scales-1))
    return sigma, sigma_next, sigma_min

def nt_xent_loss(q, k, accelerator, tau=0.2):
    # q is online logits
    q = F.normalize(q, dim=-1)
    k = F.normalize(k.detach(), dim=-1)
    targets = accelerator.gather(k)

    logits = (q @ targets.T).float() / tau

    labels = torch.arange(q.shape[0], device=q.device)
    labels = labels + accelerator.process_index * q.shape[0]
    return F.cross_entropy(logits, labels)

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
        
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)


def main():
    # set up config
    dataloader_config = DataLoaderConfiguration(non_blocking=True)
    accelerator = Accelerator(mixed_precision="bf16", dataloader_config=dataloader_config)
    
    cfg = DefaultConfig()
    ############################################## for training RCM ###########
    cfg.warmup_steps = 10000
    cfg.warmup_epochs = -1
    cfg.ema_decay = 0.99

    cfg.image_size = 256
    cfg.global_crops_scale = (0.08, 1.0)
    cfg.weight_decay = 0.03
    cfg.min_lr = 0.0
    cfg.seed = 1234
    cfg.parse_args() 
    cfg.rcm_type = cfg.dit_type
    #############################################################################
    timestamp_list = [cfg.timestamp]
    broadcast_object_list(timestamp_list, from_process=0)
    cfg.timestamp = timestamp_list[0]
    cfg.results_dir = f'./exp/epg/rcm_{cfg.timestamp}/'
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
        dataset.transform =  RCMCropAugmentation(cfg)
        dataloader = tud.DataLoader(dataset, batch_size=cfg.local_batch_size, shuffle=True, num_workers=10, pin_memory=True, drop_last=True) 
    else:
        from datasets.rcm_dali_loader import RCMDaliLoader
        dataloader = RCMDaliLoader(dataset, cfg, accelerator)
    model = models_dict[cfg.rcm_type](img_size=cfg.image_size, qkv_bias=False, qk_norm=False, drop_path_rate=0.0)
    if accelerator.num_processes > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    ema = copy.deepcopy(model).to(accelerator.device).requires_grad_(False)
    # accelerator.register_for_checkpointing(ema) # By default, Accelerator doesn't save EMA, so register it. 
    
    # optimizer
    lr = cfg.blr * cfg.global_batch_size / 256
    accelerator.print(f'Actual learning rate:{lr}')



    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),weight_decay=cfg.weight_decay)
    accelerator.print(optimizer)

    # model = torch.compile(model)
    model, optimizer= accelerator.prepare(model,  optimizer)
    if cfg.data_backend == 'pil':
        dataloader = accelerator.prepare(dataloader)
    cosine_value = lambda start,end, step, total_steps: end + 0.5 * (start-end) * (1 + np.cos(np.pi*step/total_steps))
    total_steps, warmup_steps = cfg.epochs * len(dataloader), cfg.warmup_steps
    accelerator.print(f"Num proccess: {accelerator.num_processes}; Mixed precision: {accelerator.mixed_precision}")
    accelerator.print(f"Dataset size: {len(dataset)} images")

    # num_params = sum(p.numel() for p in model.parameters())
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad) 
    accelerator.print(f"Model {cfg.rcm_type} has trainable {num_params/1e6:.6f} M parameters.")
    accelerator.print(
        f"Parameter dtypes -> model: {next(model.parameters()).dtype}"
    )

    # start training
    update_ema(ema, accelerator.unwrap_model(model), decay=0)  # Initialize EMA with the same weights as the model

    model.train() # important, train(). => class dropout.
    ema.eval()
    start_epoch,train_steps, log_steps, running_loss, running_contrastive_loss, running_consistency_loss= 1,0,0,0,0,0
    train_start_time = time()
    for epoch in range(start_epoch, cfg.epochs+1):
        accelerator.print(f"[Exp Id: {cfg.timestamp}] | Start Epoch {epoch}/{cfg.epochs}...")
        for x, _ in dataloader:
            if train_steps < warmup_steps:
                lr_now = lr * train_steps / (warmup_steps -1)
            else:
                lr_now = cosine_value(lr, cfg.min_lr, train_steps-warmup_steps, total_steps-warmup_steps)
            for group in optimizer.param_groups: 
                group['lr'] = lr_now

            images, view1, view2 = x
            sigma, sigma_next, sigma_min = sample_noise_levels(images, train_steps, total_steps, accelerator)
            noise = torch.randn_like(images)
            noise_min = sigma_min[:,None,None,None] * noise
            with accelerator.autocast():
                # Part 1) augmented data pairs
                z1, _ = rcm_forward(model, view1 + noise_min, sigma_min) # online(view1)
                z2, _ = rcm_forward(model, view2 + noise_min, sigma_min) # online(view2)
                with torch.no_grad():
                    z1_target, _ = rcm_forward(ema, view1 + noise_min, sigma_min) # ema(view1)
                    z2_target, _ = rcm_forward(ema, view2 + noise_min, sigma_min) # ema(view2)

                contrastive_loss = nt_xent_loss(z1, z2_target, accelerator,tau=0.2) + nt_xent_loss(z2, z1_target, accelerator, tau=0.2)

                # Part 2)Temporally adjacent data pairs
                noisy_images = images + sigma[:, None,None,None] * noise
                _, h = rcm_forward(model, noisy_images, sigma)

                with torch.no_grad():
                    cleaner_images = images + sigma_next[:, None,None,None] * noise
                    _, h_target = rcm_forward(model, cleaner_images, sigma_next)

                consistency_loss = nt_xent_loss(h, h_target, accelerator, tau=0.1)
                
                loss = consistency_loss + contrastive_loss

            optimizer.zero_grad()
            accelerator.backward(loss)
            optimizer.step()
            train_steps += 1

            update_ema(ema, accelerator.unwrap_model(model), decay=cfg.ema_decay)
            log_steps += 1
            # running_reg_loss += reg_loss.detach()
            running_loss += loss.detach()  # only compare the standard FM loss.
            running_consistency_loss += consistency_loss.detach()
            running_contrastive_loss += contrastive_loss.detach()
            if train_steps % cfg.log_step_freq == 0 :
                # for efficiency, do not reduce over all gpus.                
                avg_loss = running_loss / log_steps
                avg_contrastive_loss = running_contrastive_loss / log_steps
                avg_consistency_loss = running_consistency_loss / log_steps
                elapsed = time() - train_start_time
                accelerator.print(
                    f"Step {train_steps}, Avg Loss: {avg_loss:.4f}, Avg Contrastive Loss:{avg_contrastive_loss:.4f}, Avg Consistency Loss:{avg_consistency_loss:.4f} " +
                    f"Elapsed: {elapsed:.1f}s",
                    
                    flush=True,
                )
                running_loss = 0
                running_consistency_loss = 0
                running_contrastive_loss = 0
                log_steps = 0
    
            
        if epoch % cfg.save_epoch_freq == 0 or epoch == cfg.epochs:
            accelerator.wait_for_everyone()
            
            to_save = {
                "stu": accelerator.unwrap_model(model).state_dict(),
                "ema": ema.state_dict(),
                # "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "args": cfg,
            }

            checkpoint_path = os.path.join(cfg.results_dir, f"epoch_{epoch:03d}.pth")
            if accelerator.is_main_process:
                torch.save(to_save, checkpoint_path)
            # accelerator.save_state(checkpoint_path)
            accelerator.print(f"✅ Saved checkpoint at: {checkpoint_path}")
            
if __name__ == '__main__':
    main()


#  accelerate launch --num_processes=3 train.py --batch_size 64  --epochs 500 --num_classes 10 --seed 0 --model_type 'SiT-S/2' --flow_type 'standard';