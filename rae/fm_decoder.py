#Copied from vit.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, unpack, pack, repeat, einsum

def get_2d_sincos_pos_embed(embed_dim, grid_size):
    assert embed_dim % 4 == 0
    d = embed_dim // 4
    omega = torch.arange(d, dtype=torch.float32) / d
    freq = 1. / 10000.0**omega
    pos_h, pos_w = torch.arange(grid_size,dtype=torch.float32), torch.arange(grid_size, dtype=torch.float32)
    freq_h, freq_w = einsum(pos_h, freq, 'h,d -> h d'), einsum(pos_w, freq, 'w,d -> w d')
    freq_h, freq_w = repeat(freq_h, 'h d -> h w d',  w = grid_size), repeat(freq_w, 'w d -> h w d',  h = grid_size)
    pos = torch.cat([freq_w.sin(),freq_w.cos(),freq_h.sin(),freq_h.cos()],dim=-1)
    pos = rearrange(pos, 'h w d -> (h w) d')
    return pos

    # freq_half = torch.cat([freq_h, freq_w], dim=-1)
    # freq_half = rearrange(freq_half, 'h w half_embed_dim -> (h w) half_embed_dim')
    # pos_embed = torch.cat([freq_half.sin(), freq_half.cos()],dim=-1)
    # return pos_embed

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim, frequency_embedding_size=256):
        super().__init__()
        self.W = nn.Parameter(torch.randn(frequency_embedding_size))
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, t):
        t = t[:, None] * self.W[None, :] * 2 * torch.pi
        t = torch.cat([t.sin(), t.cos()], dim=-1)
        return self.mlp(t)
    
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
    def __init__(self, dim, num_heads, mlp_ratio, qkv_bias, qk_norm):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-12)
        self.attn = Attention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(dim, eps=1e-12)
        self.ffn = Mlp(in_dim = dim, hidden_dim = int(mlp_ratio * dim))
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6)
        )
    def forward(self, x, c):
        modulate = lambda x, shift, scale: x * (1 + scale) + shift
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x),shift_msa, scale_msa))
        x = x + gate_mlp * self.ffn(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, dim, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, eps=1e-12)
        self.linear = nn.Linear(dim, patch_size*patch_size*out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim*2)
        )
    # 
    # @torch.compile
    def forward(self, x, c):
        """
        x: (B, N, D)
        c: (B, D)
        """
        modulate = lambda x, shift, scale: x * (1 + scale) + shift
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1) # (B,N)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class Decoder(nn.Module):
    def __init__(self, img_size=224, in_channels=3,patch_size=16, encoder_dim=768, num_classes=1000, dim=384, depth=12, num_heads=6, mlp_ratio=4.0, qkv_bias=True, qk_norm=False):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.encoder_dim= encoder_dim
        self.dim = dim
        self.in_channels = in_channels
        self.num_patches = (img_size // patch_size) **2

        # self.patch_emb = PatchEmbed(patch_size=patch_size, in_channels=in_channels, dim=dim)
        self.t_embedder = TimestepEmbedder(hidden_dim=dim)
        self.encoder2decoder = nn.Linear(encoder_dim, dim) # PatchEmb in RAE
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        pos = torch.zeros(1,1+self.num_patches, dim)
        pos[:,1:] = get_2d_sincos_pos_embed(self.dim, self.img_size // self.patch_size)
        self.pos_embed = nn.Parameter(pos)
        self.blocks = nn.ModuleList(
            ViTBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_norm=qk_norm) for i in range(depth) 
            )
        
        self.final_layer = FinalLayer(dim, patch_size=self.patch_size, out_channels=self.in_channels)
        # self.norm = nn.LayerNorm(dim, eps=1e-12)
        # self.head = nn.Linear(dim, num_classes)
        # self.head = nn.Linear(dim, self.in_channels * self.patch_size * self.patch_size)

        # self.init_weights()
        
    def init_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.apply(_basic_init) # For LayerNorm, default: weight=1 bias=0

        # nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)


    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}
    
    def forward(self, x, t):
        # x: (B, N, D_en)
        # t: (B, D)
        x = self.encoder2decoder(x) # (B,N, D_en) -> (B,N,D)

        cls_tokens = repeat(self.cls_token, '1 1 d -> B 1 d', B = x.shape[0])
        x = torch.cat([cls_tokens,x],dim=1)
        t = self.t_embedder(t)[:,None,:]
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x,t) 

        # out = self.head(self.norm(x[:,1:])) #[B,1, num_classes]
        out = self.final_layer(x[:,1:],t)
        out = rearrange(out, 'B (H W) (P1 P2 C) -> B C (H P1) (W P2)', H = self.img_size // self.patch_size, C = self.in_channels, P1=self.patch_size)

        return out
    

def Decoder_S_16(**kwargs):
    return Decoder(depth=6, dim=768, num_heads=12, patch_size=16, **kwargs)

def Decoder_B_16(**kwargs):
    return Decoder(depth=12, dim=768, num_heads=12, patch_size=16, **kwargs)

def Decoder_L_16(**kwargs):
    return Decoder(depth=24,  dim=1024, num_heads=16, patch_size=16, **kwargs)

def Decoder_XL_16(**kwargs):
    return Decoder(depth=28,  dim=1152, num_heads=16, patch_size=16,  mlp_ratio=4096/1152, **kwargs)

def Decoder_H_16(**kwargs):
    return Decoder(depth=32,  dim=1280, num_heads=16, patch_size=16, **kwargs)



Decoder_models = {
    "Decoder-B/16": Decoder_B_16,
    "Decoder-S/16": Decoder_S_16,
    "Decoder-L/16": Decoder_L_16,
    "Decoder-XL/16": Decoder_XL_16,
}