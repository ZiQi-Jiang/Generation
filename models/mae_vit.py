import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat, einsum

def get_2d_sincos_pos_embed(embed_dim, grid_size):
    assert embed_dim % 4 == 0
    d = embed_dim // 4
    omega = torch.arange(d, dtype=torch.float32) / d
    freq = 1. / 10000.0**omega
    pos_h, pos_w = torch.arange(grid_size,dtype=torch.float32), torch.arange(grid_size, dtype=torch.float32)
    freq_h, freq_w = einsum(pos_h, freq, 'h,d -> h d'), einsum(pos_w, freq, 'w,d -> w d')
    freq_h, freq_w = repeat(freq_h, 'h d -> h w d',  w = grid_size), repeat(freq_w, 'w d -> h w d',  h = grid_size)
    freq_half = torch.cat([freq_h, freq_w], dim=-1)
    freq_half = rearrange(freq_half, 'h w half_embed_dim -> (h w) half_embed_dim')
    pos_embed = torch.cat([freq_half.sin(), freq_half.cos()],dim=-1)
    return pos_embed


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
        q,k, v = rearrange(self.qkv(x), ' B N (three h d) -> three B h N d', three = 3, h = self.num_heads)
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


class MAE(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1000, encoder_dim=384,decoder_dim=512, encoder_depth=12,decoder_depth=8, num_heads=6, mlp_ratio=4.0, drop_path_rate=0.1, qkv_bias=True, qk_norm=False):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.encoder_dim = encoder_dim
        self.encoder_depth = encoder_depth
        self.decoder_dim = decoder_dim
        self.decoder_depth = decoder_depth
        self.num_patches = (img_size // patch_size) **2

        self.patch_emb = PatchEmbed(patch_size=patch_size, in_channels=in_channels, dim=encoder_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        self.mask_token = nn.Parameter(torch.zeros(1,1, encoder_dim))
        self.register_buffer('encoder_pos_embed', torch.zeros(1, self.num_patches+1, encoder_dim))
        self.register_buffer('decoder_pos_embed', torch.zeros(1, self.num_patches+1, decoder_dim))


        self.encoder = nn.ModuleList(ViTBlock(dim=encoder_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_norm=qk_norm, drop_prob=0) 
                                     for i in range(encoder_depth))
        

        self.e2d_projector = nn.Linear(encoder_dim, decoder_dim)
        self.decoder = nn.ModuleList(ViTBlock(dim=decoder_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_norm=qk_norm, drop_prob=0) 
                                     for i in range(decoder_depth))
        self.init_weights()
        
    def init_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.encoder_pos_embed[0,1:] = get_2d_sincos_pos_embed(self.encoder_dim, self.img_size//self.patch_size)
        self.decoder_pos_embed[0,1:] = get_2d_sincos_pos_embed(self.decoder_dim, self.img_size//self.patch_size)

        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.apply(_basic_init) # For LayerNorm, default: weight=1 bias=0


    def forward(self,x):
        # x: (B, C, H, W)
        x = self.patch_emb(x) #(B, C, H,W) -> (B,N,enc_dim)
        



    
