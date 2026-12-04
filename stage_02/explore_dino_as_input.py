import torch
import torch.nn.functional as F
import sys
import os
from config import DefaultConfig, SimpleLogger
from copy import deepcopy
from torchvision.transforms import Compose, Lambda, RandomHorizontalFlip, ToTensor, PILToTensor,Normalize
from torchvision.datasets import ImageFolder
import torch.utils.data as tud
from time import time
from einops import rearrange, repeat
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed, broadcast_object_list
from models.dino_input_jit import JiT_models
from models.utils import dino_cross_entropy
import numpy as np
from PIL import Image
import timm
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


def calculate_pairwise_distance(h):
    # h: [B, TD]
    # memory-efficient
    with torch.autocast(device_type=h.device.type, enabled=False):
        z = h.float()
        norm_sq = z.square().sum(dim=1,keepdim=True) #[B, 1]
        dist = ((norm_sq + norm_sq.T) - 2.0 * z @ z.T).clamp_min(0.0)
        dist = dist / h.shape[1] # normalize by feature dimension
        dist[range(dist.shape[0]), range(dist.shape[0])] = 0.0
    return dist

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
        
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        if param.requires_grad:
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

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])

def main(cfg):
    # set up config
    dataloader_config = DataLoaderConfiguration(non_blocking=True)
    accelerator = Accelerator(mixed_precision="bf16", dataloader_config=dataloader_config)
    
    timestamp_list = [cfg.timestamp]
    broadcast_object_list(timestamp_list, from_process=0)
    cfg.timestamp = timestamp_list[0]
    cfg.results_dir = f'./exp/{cfg.timestamp}/' # type: ignore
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
    dataset = ImageFolder(cfg.data_path)
    assert cfg.data_backend == 'dali'

    from datasets.dali_loader import JitDaliLoader
    dataloader = JitDaliLoader(dataset, cfg, accelerator)


    # TODO: proj_drop 
    model = JiT_models[cfg.dit_type](input_size=cfg.image_size, in_channels=3, num_classes=cfg.num_classes, mlp_ratio=4, dino_min_t=cfg.dino_t_min, dino_max_t=cfg.dino_t_max)
    ema = deepcopy(model).to(accelerator.device)
    for param in ema.parameters():
        param.requires_grad_(False)

    # accelerator.register_for_checkpointing(ema) # By default, Accelerator doesn't save EMA, so register it. 
    
    # optimizer
    lr = cfg.blr * cfg.global_batch_size / 256
    accelerator.print(f'Actual learning rate:{lr}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0)
    accelerator.print(optimizer)

    # linear warmup, then constant
    warmup_steps = cfg.warmup_epochs * len(dataloader)
    # lr_lambda = lambda cur_step : cur_step / warmup_steps if cur_step < warmup_steps else 1.0 
    # scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=lr_lambda)

    # model = torch.compile(model)
    model, optimizer = accelerator.prepare( model,  optimizer)

    accelerator.print(f"Num proccess: {accelerator.num_processes}; Mixed precision: {accelerator.mixed_precision}")
    accelerator.print(f"Dataset size: {len(dataset)} images")

    # num_params = sum(p.numel() for p in model.parameters())
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    accelerator.print(f"Model {cfg.dit_type} has trainable {num_params/1e6:.6f} M parameters.")
    accelerator.print(
        f"Parameter dtypes -> model: {next(model.parameters()).dtype}"
    )

    # start training
    update_ema(ema, accelerator.unwrap_model(model), decay=0)  # Initialize EMA with the same weights as the model


    model.train() # important, train(). => class dropout.
    accelerator.unwrap_model(model).dino_model.eval()
    ema.eval() # self.training = False, for sra.
    start_epoch,train_steps, log_steps, running_fm_loss, running_reg_loss = 1,0,0,0,0
    train_start_time = time()
    # if cfg.resume_exp is not None: # resume training
    #     accelerator.print(f"Resuming from experiment: {cfg.resume_exp}, epoch: {cfg.resume_epoch:03d}")
    #     ckpt_path = os.path.join('exp',cfg.resume_exp, f'epochs_{cfg.resume_epoch:03d}')
    #     accelerator.load_state(ckpt_path) 
    #     start_epoch = cfg.resume_epoch + 1
    rng = torch.Generator(accelerator.device).manual_seed(42) # for negative sampling.
    mean = torch.tensor([0.485, 0.456, 0.406], device=accelerator.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=accelerator.device).view(1, 3, 1, 1)

    for epoch in range(start_epoch, cfg.epochs+1):
        accelerator.print(f"[Exp Id: {cfg.timestamp}] | Start Epoch {epoch}/{cfg.epochs}...")

        for raw_x, raw_y in dataloader: 
            if train_steps < warmup_steps:
                lr_now = lr * train_steps / (warmup_steps - 1)
            else:
                lr_now = lr

            for group in optimizer.param_groups:
                group['lr'] = lr_now
            # x1: (B,C,H,W)
            # y: (B,)
            
            # 1. scale x to [-1, 1]
            raw_x = raw_x.to(accelerator.device, non_blocking=True).to(torch.float32).div_(255) # (0,1)
            x1 = (raw_x - mean) / std 

            # dropout labels, here we use constant dropout ratio as 0.1
            drop_ids = torch.rand(raw_y.shape[0], device=raw_y.device) < cfg.drop_class
            y =  torch.where(drop_ids, cfg.num_classes, raw_y) # label dropout for cfg.

            with accelerator.autocast():
                
                # logit-normal time sampling
                # z = torch.randn(x1.shape[0], device=x1.device) * cfg.P_std + cfg.P_mean
                # t = torch.sigmoid(z)
                t = torch.rand((x1.shape[0],)).to(accelerator.device) # [B_local, ]
                t= rearrange(t, 'b -> b 1 1 1')

                # flow matching:predict x0, regress v.
                # x0 = torch.randn_like(x1) * cfg.noise_scale
                x0 = torch.randn_like(x1)
                xt = x0 * (1 - t) + x1 * t

                v_target = (x1 - xt) / (1-t).clamp_min(0.05)
                x1_pred = model(xt, t.flatten(), y)
                v_pred = (x1_pred - xt) / (1 - t).clamp_min(0.05)
                fm_loss = (v_target - v_pred)**2 # (B, C, H, W)
                fm_loss = fm_loss.mean(dim=[1,2,3]).mean()
                loss = fm_loss 
            optimizer.zero_grad()
            accelerator.backward(loss)
            optimizer.step()
            update_ema(ema, accelerator.unwrap_model(model), decay=cfg.ema_decay)
            train_steps += 1
            log_steps += 1
            running_fm_loss += fm_loss.detach() 
            if train_steps % cfg.log_step_freq == 0 :
                running_fm_loss = accelerator.reduce(running_fm_loss.detach(), reduction="mean")
                avg_fm_loss = running_fm_loss / log_steps
                elapsed = time() - train_start_time
                accelerator.print(
                    f"Step {train_steps}, Avg_fm_Loss: {avg_fm_loss:.4f}, Avg_sample_t:{t.mean().item():.4f} " +
                    f"Elapsed: {elapsed:.1f}s",
                    flush=True,
                )
                running_fm_loss = 0
                log_steps = 0
    
            
        if epoch % cfg.save_epoch_freq == 0:
            accelerator.wait_for_everyone()
            
            to_save = {
                "model": accelerator.unwrap_model(model).state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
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
    parser.add_argument('--dino_t_min', type=float, default=0.0)
    parser.add_argument('--dino_t_max', type=float, default=1.0)
    args, remaining_args = parser.parse_known_args()
    cfg = DefaultConfig()
    cfg.parse_args(remaining_args) 
    cfg.dino_t_min = args.dino_t_min
    cfg.dino_t_max = args.dino_t_max
    main(cfg)


#  accelerate launch --num_processes=3 train.py --batch_size 64  --epochs 500 --num_classes 10 --seed 0 --dit_type 'SiT-S/2' --flow_type 'standard';