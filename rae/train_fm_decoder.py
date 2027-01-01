import torch
import torch.nn.functional as F
import sys
import os
import torch.utils.data as tud
from config import DefaultConfig, SimpleLogger
from torchvision.datasets import ImageFolder
import torch.utils.data as tud
from time import time
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed, broadcast_object_list
from copy import deepcopy
from models.dinov2 import DINOV2_MODELS 
from rae.disc.lpips import LPIPS
from rae.disc.stylegan_t import DinoDiscriminator
from rae.disc.diffaug import DiffAug
from rae.fm_decoder import Decoder_XL_16
from rae.jit import JiT
import numpy as np
from einops import rearrange, repeat
from torchvision.transforms import Compose, Lambda, RandomHorizontalFlip, ToTensor, PILToTensor, Normalize, Resize, InterpolationMode, RandomCrop
from PIL import Image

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
    dataset = ImageFolder(cfg.data_path)
    assert cfg.data_backend == 'pil'
    dataset.transform = Compose([
        Lambda(lambda pil_image: center_crop_arr(pil_image, cfg.image_size)),
        RandomHorizontalFlip(),
        # ToTensor(), 
        PILToTensor(), # Faster than ToTensor
        # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    
    dataloader = tud.DataLoader(dataset, batch_size=cfg.local_batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    
    dino_encoder = DINOV2_MODELS['DINOv2-B/14-REG4'](img_size=518, in_channels=3, num_classes=1000)
    if cfg.use_lpips:
        # Keep JiT initialization and data shuffling paired across LPIPS weights.
        with torch.random.fork_rng(devices=[]):
            lpips = LPIPS().to(accelerator.device).eval().requires_grad_(False)
    disc = DinoDiscriminator().to(accelerator.device) # DINO-S/8
    del dino_encoder.head
    weights = torch.load('./data/official_ckpts/dinov2_vitb14_reg4_pretrain.pth', map_location='cpu', weights_only=True)
    weights = {k.replace('patch_embed.proj', 'patch_emb.conv').replace('.mlp', '.ffn'):v for k, v in weights.items() if k !='mask_token'}
    dino_encoder.load_state_dict(weights, strict=True)
    dino_encoder.to(accelerator.device).eval().requires_grad_(False)
    disc_aug = DiffAug(prob=1.0, cutout=0.0)
    # RAE Decoder
    assert cfg.dit_type == 'JiT-XL/16'
    if cfg.dit_type == 'RAE_Decoder':
        model = Decoder_XL_16(img_size=cfg.image_size, encoder_dim=768*2)
    elif cfg.dit_type == 'JiT-XL/16':
        model = JiT(input_size=cfg.image_size, mlp_ratio=4.0, in_channels=3, num_classes=1000, depth=28, hidden_size=1152, num_heads=16, bottleneck_dim=128, 
                    in_context_len=32, in_context_start=8, patch_size=16) # JiT-XL/16
    ema = deepcopy(model).to(accelerator.device).eval().requires_grad_(False)
    raw_model = accelerator.unwrap_model(model)
    raw_disc = accelerator.unwrap_model(disc)
    # lr = cfg.dino_blr * cfg.global_batch_size / 256
    lr = cfg.blr * cfg.global_batch_size / 256
    accelerator.print(f'Actual learning rate:{lr}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0)
    disc_optimizer = torch.optim.AdamW(disc.heads.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0)
    accelerator.print(optimizer)
    # model = torch.compile(model)
    model, optimizer, disc, disc_optimizer = accelerator.prepare(model,  optimizer, disc, disc_optimizer)
    dataloader = accelerator.prepare(dataloader)
    cosine_value = lambda start,end, step, total_steps: end + 0.5 * (start-end) * (1 + np.cos(np.pi*step/total_steps))
    total_steps, warmup_steps = cfg.epochs * len(dataloader), cfg.warmup_epochs * len(dataloader)
    def get_lr(step):
        if step < warmup_steps:
            lr_now = lr * (step + 1) / (warmup_steps )
        else:
            lr_now = lr
            # lr_now = cosine_value(lr, cfg.min_lr, step-warmup_steps, total_steps-warmup_steps)
        return float(lr_now)
    accelerator.print(f"Num proccess: {accelerator.num_processes}; Mixed precision: {accelerator.mixed_precision}")
    accelerator.print(f"Dataset size: {len(dataset)} images")
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    accelerator.print(f"Model {cfg.dit_type} has trainable {num_params/1e6:.6f} M parameters.")
    accelerator.print(f"Parameter dtypes -> model: {next(model.parameters()).dtype}")

    update_ema(ema, accelerator.unwrap_model(model), decay=0)  # Initialize EMA with the same weights as the model
    model.train() # important, train(). => class dropout.
    ema.eval()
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
    start_epoch, train_steps, log_steps, running_stats, train_start_time = 1, 0, 0, {}, time()
    gan_loss = weight = d_loss = d_grad_norm = mean.new_zeros(())
    for epoch in range(start_epoch, cfg.epochs+1):
        accelerator.print(f"[Exp Id: {cfg.timestamp}] | Start Epoch {epoch}/{cfg.epochs}...")
        for x, _ in dataloader:
            if cfg.use_gan:
                train_disc = train_steps >= 6 * len(dataloader)
                use_gan = train_steps >= 8 * len(dataloader)
            else:
                use_gan = train_disc = False
            # lr scheduler
            for group in optimizer.param_groups:
                group['lr'] = get_lr(train_steps)
            if train_disc:
                disc_steps = train_steps - 6 * len(dataloader)
                for group in disc_optimizer.param_groups:
                    group['lr'] = get_lr(disc_steps)
                
            x1 = x.to(accelerator.device, non_blocking=True).to(torch.float32).div_(255) #[0, ]
            with accelerator.autocast():
                if cfg.midpoint_type == 'x': # JiT-Style 
                    z = 2.0*x1 - 1.0 
                    z = z/2 + torch.randn_like(z) * 0.5
                elif cfg.midpoint_type == 'z':  # RAE-Style
                    with torch.no_grad(),torch.autocast('cuda', enabled=False):
                        dino_input = F.interpolate(x1, size=(224, 224), mode='bicubic', align_corners=False)
                        z = dino_encoder.forward_feature((dino_input-mean)/std)[:,5:]
                        # z = dino_encoder.norm(z)#[B,N,D]
                        if cfg.z_norm == 'layernorm':
                            z = F.layer_norm(z, (z.shape[-1],), eps=1e-6) # no affine in RAE, Trick 1
                            z = z / latent_std
                        elif cfg.z_norm == 'rmsnorm':
                            z =  F.rms_norm(z, (z.shape[-1],), eps=1e-6)
                            z = z / latent_std
                        elif cfg.z_norm == '3_channels' or cfg.z_norm == '768_channels':
                            z = (z - dino_mean) / dino_std
                        z = rearrange(z, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)', h=16, p1=16, p2=16)
                        z_disc = z
                        z = z + cfg.noise_aug_scale  * torch.randn_like(z) #Trick 2\
                x1_rgb = x1
                # x1 = (x1 - mean) / std #ImageNet Normalized
                x1 = 2 * x1_rgb - 1
                if cfg.t_scheduler == 'uniform':
                    t = cfg.t_min + (cfg.t_max - cfg.t_min) * torch.rand((x1.shape[0],),device=accelerator.device) # [B_local, ], [t_min, t_max]
                elif cfg.t_scheduler == 'logit-norm':
                    t = torch.randn((x1.shape[0],), device=accelerator.device) * cfg.P_std + cfg.P_mean
                    t = torch.sigmoid(t)
                y = torch.full_like(t, 1000, dtype=torch.long)

                # x1_token = rearrange(x1, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=16, p2=16)

                if cfg.fm_type == 'cfm':
                    xt = t[:,None,None,None] * x1 + (1-t[:,None,None,None]) * torch.randn_like(x1_rgb) #[B, 3, 256, 256]
                    x_hat = model(xt+z,t, y).float() #[]
                elif cfg.fm_type == 'fm':
                    xt = t[:,None,None,None] * x1 + (1-t[:,None,None,None]) * z #[B,3, 256, 256]
                    x_hat = model(xt,t, y).float() #[-1,1]

                x_hat_rgb = (x_hat + 1) / 2 #[0,1]
                if cfg.use_lpips:
                    lpips_loss = lpips(x_hat, x1).mean()
                else:
                    lpips_loss = x_hat.new_zeros(())

                # if cfg.loss_type == 'l2':
                if cfg.loss_space == 'x':
                    error = (x_hat.float()-x1.float())
                elif cfg.loss_space == 'v':
                    error = (x_hat.float()-x1.float()) / (1-t[:,None,None,None]).clamp_min(0.05)

                if cfg.loss_type == 'l2':
                    fm_loss = error.square().mean()
                elif cfg.loss_type == 'l1':
                    fm_loss = error.abs().mean()

                rec_loss = fm_loss + lpips_loss * cfg.lpips_lam
                loss = rec_loss
                if use_gan:
                    fake_aug = disc_aug.aug( 2 * x_hat_rgb - 1)
                    logits_fake = disc(fake_aug)
                    gan_loss = -logits_fake.float().mean()
                
            if use_gan:
                # adaptive weights
                rec_grad = torch.autograd.grad(rec_loss, accelerator.unwrap_model(model).final_layer.linear.weight, retain_graph=True)[0]
                gan_grad = torch.autograd.grad(gan_loss, accelerator.unwrap_model(model).final_layer.linear.weight, retain_graph=True)[0]
                weight = torch.clamp(rec_grad.float().norm() / (gan_grad.float().norm() + 1e-6), min=0.0, max=1e4).detach()
                loss = loss + 0.75 * weight * gan_loss
            optimizer.zero_grad()
            accelerator.backward(loss)
            grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_norm=float('inf')) # no clip, only get the grad norm
            optimizer.step()
            update_ema(ema, accelerator.unwrap_model(model), decay=cfg.ema_decay)     
                
            # update discriminator
            if train_disc: 
                model.eval()
                disc.train()
                accelerator.unwrap_model(disc).backbone.eval()
                accelerator.unwrap_model(disc).heads.requires_grad_(True)
                with accelerator.autocast():
                    with torch.no_grad():
                        x_fake = model(z_clean, torch.zeros_like(t)).float() * std + mean # to RGB [0, 1]
                        x_fake = (x_fake.clamp(0, 1) * 255).round() / 255 # same precision as real image
                    fake_input, real_input = disc_aug.aug(2*x_fake-1), disc_aug.aug(2*x1_rgb-1)
                    logits_fake, logits_real = disc(fake_input), disc(real_input)
                    # hingle loss
                    real, fake = F.relu(1 - logits_real.float()).mean(), F.relu(1 + logits_fake.float()).mean()
                    d_loss = 0.5 * ( fake + real)
                disc_optimizer.zero_grad()
                accelerator.backward(d_loss)
                d_grad_norm = accelerator.clip_grad_norm_(disc.parameters(), max_norm=float('inf')) # only get the value
                disc_optimizer.step()
                disc.eval()
                model.train()
            train_steps +=1
            log_steps +=1
            with torch.no_grad():
                mse = F.mse_loss((x_hat_rgb).clamp(0, 1), x1_rgb)
                psnr = -10 * torch.log10(mse.clamp_min(1e-10))
                stats = { 'loss': loss, cfg.loss_type: fm_loss, 'lpips_loss':lpips_loss, 'gan': gan_loss,'d_loss': d_loss,
                          'weight': weight,'grad_norm': grad_norm,'d_grad_norm': d_grad_norm, 'psnr': psnr,}
                for k, v in stats.items():
                    running_stats[k] = running_stats.get(k, 0) + v.detach().float()          
            
                if train_steps % cfg.log_step_freq == 0 or train_steps % len(dataloader) == 0:
                    values = torch.stack(list(running_stats.values()))
                    values = accelerator.reduce(values, reduction='mean')
                    values = (values / log_steps).tolist()

                    msg = ' | '.join( f'{k}={v:.5f}' for k, v in zip(running_stats, values))

                    lr_now = optimizer.param_groups[0]['lr']
                    d_lr_now = disc_optimizer.param_groups[0]['lr'] if train_disc else 0.

                    elapsed = time() - train_start_time

                    accelerator.print(f'Epoch={epoch} | Step={train_steps} | lr={lr_now:.3e} | d_lr={d_lr_now:.3e} | {msg} | sec/step={elapsed/log_steps:.3f}',flush=True)

                    running_stats.clear()
                    log_steps = 0
                    train_start_time = time()
    
        if epoch % cfg.save_epoch_freq == 0 or epoch == cfg.epochs:
            accelerator.wait_for_everyone()
            
            to_save = {
                "decoder": raw_model.state_dict(),
                "ema": ema.state_dict(),
                "disc": raw_disc.heads.state_dict(),
                "optimizer": optimizer.state_dict(),
                "disc_optimizer": disc_optimizer.state_dict(),
                "epoch": epoch,
                "train_steps": train_steps,
                "args": vars(cfg),
            }

            checkpoint_path = os.path.join(cfg.results_dir, f"epoch_{epoch:03d}.pth")
            if accelerator.is_main_process:
                torch.save(to_save, checkpoint_path)
            # accelerator.save_state(checkpoint_path)
            accelerator.wait_for_everyone()
            accelerator.print(f"✅ Saved checkpoint at: {checkpoint_path}")
            
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--noise_aug_scale', type=float, default=0.8)
    parser.add_argument('--t_min',type=float,default=0.0)
    parser.add_argument('--t_max',type=float, default=1.0)
    parser.add_argument('--use_lpips', action='store_true')
    parser.add_argument('--use_gan', action='store_true')
    parser.add_argument('--loss_type', type=str, default='l2')
    parser.add_argument('--loss_space', type=str, default='x')
    parser.add_argument('--lpips_lam',type=float, default=1.0)
    parser.add_argument('--save_epoch_freq', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--t_scheduler', type=str, default='uniform')
    parser.add_argument('--z_norm', type=str)
    parser.add_argument('--fm_type', type=str)
    parser.add_argument('--midpoint_type', type=str, default='z')
    args, remaining_args = parser.parse_known_args()
    cfg = DefaultConfig()
    cfg.parse_args(remaining_args) 
    vars(cfg).update(vars(args))

    main(cfg)

#  accelerate launch --num_processes=3 train.py --batch_size 64  --epochs 500 --num_classes 10 --seed 0 --model_type 'SiT-S/2' --flow_type 'standard';
