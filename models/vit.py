import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from models.utils import DropPath

from einops import rearrange, unpack, pack, repeat

class DropPath(nn.Module):

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class PatchEmbed(nn.Module):
    # [B, C, H, W] -> [B, N, D]
    def __init__(self,  patch_size, in_channels, dim):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=dim, kernel_size= patch_size, stride= patch_size) # [B, C, H, W] -> [B, D, p, p]
    def forward(self, x):
        x = self.conv(x) #[B,D, p, p]
        x = rearrange(x, 'B D p1 p2 -> B (p1 p2) D')
        return x
    
class Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias, qk_norm):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim*3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        # modern QK-Norm:
        self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()

    def forward(self, x):
        B, N, D = x.shape
        qkv = rearrange(self.qkv(x), ' B N (three h d) -> three B h N d', three = 3, h = self.num_heads)
        q,k,v = qkv.unbind(0)

        q,k = self.q_norm(q), self.k_norm(k)

        
        x = F.scaled_dot_product_attention(q, k, v)
        # attn = (q @ k.transpose(-1, -2)) * self.scale # [B, h, N, N]
        # attn = attn.softmax(dim=-1)
        # x = attn @ v # [B, h, N, D]

        x = rearrange(x, 'B h N D -> B N (h D)')
        x = self.proj(x)

        return x


class Mlp(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, in_dim)
    
    def forward(self,x):
        return self.fc2(self.act(self.fc1(x)))


class ViTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, qkv_bias, qk_norm,drop_prob):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = Mlp(in_dim = dim, hidden_dim = int(mlp_ratio * dim))
        self.drop_path = DropPath(drop_prob= drop_prob)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1000, dim=384, depth=12, num_heads=6, mlp_ratio=4.0, drop_path_rate=0.1, qkv_bias=True, qk_norm=False):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.dim = dim
        self.num_patches = (img_size // patch_size) **2

        self.patch_emb = PatchEmbed(patch_size=patch_size, in_channels=in_channels, dim=dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches+1, dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList(
            ViTBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_norm=qk_norm, drop_prob=dpr[i]) for i in range(depth) 
            )
        
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)

        self.init_weights()
        
    def init_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.apply(_basic_init) # For LayerNorm, default: weight=1 bias=0

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)


    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}
    
    def forward(self, x):
        x = self.patch_emb(x) #[B,C,H,W] -> [B,N,D]

        cls_tokes = repeat(self.cls_token, '1 1 d -> B 1 d', B = x.shape[0])
        x = torch.cat([cls_tokes,x],dim=1)

        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)

        out = self.head(self.norm(x[:,0])) #[B,1, num_classes]
        return out
    

def ViT_S_16(**kwargs):
    return ViT(depth=6, dim=768, num_heads=12, patch_size=16, **kwargs)

def ViT_B_16(**kwargs):
    return ViT(depth=12, dim=768, num_heads=12, patch_size=16, **kwargs)

def ViT_L_16(**kwargs):
    return ViT(depth=24,  dim=1024, num_heads=16, patch_size=16, **kwargs)

def ViT_XL_16(**kwargs):
    return ViT(depth=28,  dim=1152, num_heads=16, patch_size=16, **kwargs)

def ViT_H_16(**kwargs):
    return ViT(depth=32,  dim=1280, num_heads=16, patch_size=16, **kwargs)



ViT_models = {
    "ViT-B/16": ViT_B_16,
    "ViT-S/16": ViT_S_16,
    "ViT-L/16": ViT_L_16,
}