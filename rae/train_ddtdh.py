import torch
import sys
import os
from config import DefaultConfig, SimpleLogger
from copy import deepcopy
from torchvision.transforms import Compose, Lambda, RandomHorizontalFlip, ToTensor, PILToTensor, Normalize
from torchvision.datasets import ImageFolder
import torch.utils.data as tud
from time import time
from einops import rearrange, repeat
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed, broadcast_object_list
# from models.ddt import DDT_models
from rae.ddtdh import DDTDH_models
from PIL import Image
import numpy as np
from models.dinov2 import DINOV2_MODELS
import torch.nn.functional as F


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

    # TODO: proj_drop 
    dino_encoder = DINOV2_MODELS['DINOv2-B/14-REG4'](img_size=518, in_channels=3, num_classes=1000)
    del dino_encoder.head
    weights = torch.load('./data/official_ckpts/dinov2_vitb14_reg4_pretrain.pth', map_location='cpu', weights_only=True)
    weights = {k.replace('patch_embed.proj', 'patch_emb.conv').replace('.mlp', '.ffn'):v for k, v in weights.items() if k !='mask_token'}
    dino_encoder.load_state_dict(weights, strict=True)
    dino_encoder.to(accelerator.device).eval().requires_grad_(False)
    model = DDTDH_models[cfg.dit_type](input_size=16, in_channels=768, num_classes=cfg.num_classes, mlp_ratio=4)
    ema = deepcopy(model).to(accelerator.device)
    for param in ema.parameters():
        param.requires_grad_(False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=accelerator.device).reshape(1,3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=accelerator.device).reshape(1,3,1,1)
    if cfg.z_norm == '3_channels':
        dino_mean = repeat(torch.tensor([-0.158475, -0.240400, -0.408637], device=accelerator.device), 'c -> 1 1 (pp c)', pp=256)
        dino_std = repeat(torch.tensor([ 5.040447,  4.748577,  5.359335], device=accelerator.device), 'c -> 1 1 (pp c)',pp=256)
    elif cfg.z_norm == '768_channels':
        stats = torch.load('./data/official_ckpts/dinov2b_768_channels_stat.pt', map_location='cpu', weights_only=True)
        dino_mean = stats['mean'].to(accelerator.device) #[1,1,768]
        dino_std = stats['std'].to(accelerator.device)
    else:
        stats = torch.load('./data/official_ckpts/rae_dinov2_b_stat.pt', map_location='cpu', weights_only=True)
        latent_std = (stats['var'].to(accelerator.device) + 1e-5 ).sqrt()
        latent_std = rearrange(latent_std, ' d h w -> (h w) d')

    # accelerator.register_for_checkpointing(ema) # By default, Accelerator doesn't save EMA, so register it. 
    # optimizer
    # effective_bs = cfg.local_batch_size * accelerator.num_processes
    lr = cfg.blr * cfg.global_batch_size / 256
    accelerator.print(f'Actual learning rate:{lr}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0) # dino use (0.9, 0.999)
    accelerator.print(optimizer)


    # model = torch.compile(model)
    if cfg.data_backend == 'pil':
        dataloader = accelerator.prepare(dataloader)
    
    # linear warmup, then constant
    # warmup_steps = cfg.warmup_epochs * len(dataloader)
    # lr_lambda = lambda cur_step : cur_step / warmup_steps if cur_step < warmup_steps else 1.0 
    # scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=lr_lambda)
    cosine_value = lambda start,end, step, total_steps: end + 0.5 * (start-end) * (1 + np.cos(np.pi*step/total_steps))
    total_steps, warmup_steps = cfg.epochs * len(dataloader), cfg.warmup_epochs * len(dataloader)
    model, optimizer,= accelerator.prepare( model,  optimizer)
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
    ema.eval()
    start_epoch,train_steps, log_steps, running_loss, running_reg_loss, running_fm_loss = 1,0,0,0,0,0
    train_start_time = time()

    for epoch in range(start_epoch, cfg.epochs+1):
        accelerator.print(f"[Exp Id: {cfg.timestamp}] | Start Epoch {epoch}/{cfg.epochs}...")

        for x1, y in dataloader:
            #scheduler:
            # if train_steps < warmup_steps:
            #     lr_now = lr * train_steps / (warmup_steps -1)
            # else:
            #     lr_now = cosine_value(lr, cfg.min_lr, train_steps-warmup_steps, total_steps-warmup_steps) # dino
            #     # lr_now = lr
            # for group in optimizer.param_groups:
            #     group['lr'] = lr_now
            # x1: (B,C,H,W)
            # y: (B,)
            
            # 1. scale x to [-1, 1]
            x1 = x1.to(accelerator.device, non_blocking=True).to(torch.float32).div_(255)
            # x1 = 2.0 * x1 - 1.0  
            with torch.no_grad():
                if cfg.midpoint_type == 'x': # JiT-Style 
                    z = 2.0*x1 - 1.0 
                    z = z/2 + torch.randn_like(z) * 0.5
                    z = rearrange(z, 'b c (h p1) (w p2) -> b (p1 p2 c) h w', p1=16, p2=16)
                    
                elif cfg.midpoint_type == 'z':  # RAE-Style
                    dino_input = F.interpolate(x1, size=(224,224), mode='bicubic',align_corners=False)
                    z = dino_encoder.forward_feature((dino_input-mean)/std)[:, 5:]
                    if cfg.z_norm == 'layernorm':
                        z = F.layer_norm(z, (z.shape[-1],), eps=1e-6) # no affine in RAE, Trick 1
                        z = z / latent_std
                    elif cfg.z_norm == 'rmsnorm':
                        z =  F.rms_norm(z, (z.shape[-1],), eps=1e-6)
                        z = z / latent_std
                    elif cfg.z_norm == '3_channels' or cfg.z_norm == '768_channels':
                        z = (z - dino_mean) / dino_std
                    
                    z = rearrange(z, 'b (h w) c -> b c h w', h=16, w=16) #[B, 768, 16, 16]
                    z = z + torch.randn_like(z) * cfg.noise_aug_scale
                
            # dropout labels, here we use constant dropout ratio as 0.1
            drop_ids = torch.rand(y.shape[0], device=y.device) < cfg.drop_class
            y =  torch.where(drop_ids, cfg.num_classes, y)

            with accelerator.autocast():
                # logit-normal time sampling
                t = torch.randn(x1.shape[0], device=x1.device) * cfg.P_std + cfg.P_mean
                t = torch.sigmoid(t)
                # t = torch.rand((x1.shape[0],)).to(accelerator.device) # [B_local, ]
                t= rearrange(t, 'b -> b 1 1 1')

                # flow matching:predict x0, regress v.
                noise = torch.randn_like(z) # * cfg.noise_scale
                zt = noise * (1 - t) + z * t
                # v_target = (x1 - xt) / (1-t).clamp_min(0.05)
                v_target = z - noise

                v_pred = model(zt, t.flatten(), y)
                fm_loss = (v_target - v_pred)**2 # (B, C, H, W)
                fm_loss = fm_loss.mean(dim=[1,2,3]).mean()

                loss = fm_loss 

            optimizer.zero_grad()
            accelerator.backward(loss)
            grad_norm = accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_steps += 1
            update_ema(ema, accelerator.unwrap_model(model), decay=cfg.ema_decay)
            log_steps += 1
            running_fm_loss += fm_loss.detach()
            # running_reg_loss += reg_loss.detach()
            running_loss += loss.detach()  # only compare the standard FM loss.
            if train_steps % cfg.log_step_freq == 0 :
                running_loss = accelerator.reduce(running_loss.detach(), reduction="mean")
                running_fm_loss = accelerator.reduce(running_fm_loss.detach(), reduction="mean")
                avg_loss = running_loss / log_steps
                avg_fm_loss = running_fm_loss / log_steps
                elapsed = time() - train_start_time
                accelerator.print(
                    f"Step {train_steps}, Avg Loss: {avg_loss:.4f}, Avg FM Loss:{avg_fm_loss:.4f}, Avg_sample_t:{t.mean().item():.4f},  " +
                    f"LR:{lr:.7f}, GradNorm:{grad_norm.item():.4f}, Zstd:{z.std().item():.4f} Elapsed: {elapsed:.1f}s",
                    
                    flush=True,
                )
                running_loss = 0
                running_fm_loss = 0
                log_steps = 0
    
        if epoch % cfg.save_epoch_freq == 0 or epoch == cfg.epochs:
            accelerator.wait_for_everyone()
            
            to_save = {
                "model": accelerator.unwrap_model(model).state_dict(),
                "ema": ema.state_dict(),
                "epoch": epoch,
                "args": vars(cfg),
                "steps": train_steps,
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
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--z_norm', type=str, default='layernorm')
    parser.add_argument('--noise_aug_scale', type=float, default=0.0)
    parser.add_argument('--midpoint_type', type=str, default='z')
    args, remaining_args = parser.parse_known_args()
    cfg = DefaultConfig()
    cfg.parse_args(remaining_args) 
    cfg.z_norm = args.z_norm
    cfg.noise_aug_scale = args.noise_aug_scale
    cfg.midpoint_type = args.midpoint_type
    main(cfg)

#  accelerate launch --num_processes=3 train.py --batch_size 64  --epochs 500 --num_classes 10 --seed 0 --dit_type 'SiT-S/2' --flow_type 'standard';