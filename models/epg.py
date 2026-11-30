import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from models.rcm import RCM_models as rcm_models_dict
from models.jit_clean import TimestepEmbedder, LabelEmbedder, FinalLayer
from einops import rearrange, unpack, pack, repeat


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
        self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-5) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-5) if qk_norm else nn.Identity()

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

def modulate(x,shift, scale):
    return x*(1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class EPGBlock(nn.Module):
    def __init__(self, dim, encoder_dim, num_heads, mlp_ratio, qkv_bias, qk_norm,drop_prob):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = Attention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.ffn = Mlp(in_dim = dim, hidden_dim = int(mlp_ratio * dim))
        self.skip_linear = nn.Linear(dim+encoder_dim, dim)
        self.skip_norm = nn.LayerNorm(dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(encoder_dim, dim * 6)
        )

    def forward(self, x, c, skip):
        x = self.skip_norm(self.skip_linear(torch.cat([x, skip],dim=-1))) # U-Net style
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.ffn(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class EPG(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1000, dim=384, depth=12, num_heads=6, mlp_ratio=4.0, drop_path_rate=0.1, qkv_bias=False, qk_norm=False, rcm_type=''):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.dim = dim
        self.num_patches = (img_size // patch_size) **2
        self.rcm_encoder = rcm_models_dict['RCM-B/16'](img_size=img_size, qkv_bias=False, qk_norm=False, drop_path_rate=0.0)
        self.rcm_encoder.head = nn.Identity()

        # self.t_embedder = TimestepEmbedder(hidden_size=dim)
        self.y_embedder = LabelEmbedder(num_classes=num_classes, hidden_size=self.rcm_encoder.dim)

        self.encoder_to_decoder = nn.Linear(self.rcm_encoder.dim, dim) if self.rcm_encoder.dim != dim else nn.Identity()

        self.blocks = nn.ModuleList(
            EPGBlock(dim=dim, encoder_dim=self.rcm_encoder.dim ,num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_norm=qk_norm, drop_prob=0.0) for i in range(depth) 
            )
        
        # self.final_layer = FinalLayer(hidden_size=dim, patch_size=patch_size, out_channels=in_channels)
        self.final_layer = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, patch_size*patch_size*in_channels))
        self.init_weights()
        
    def init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

        nn.init.zeros_(self.final_layer[-1].weight)
        nn.init.zeros_(self.final_layer[-1].bias)


    def no_weight_decay(self):
        return {'rcm_encoder.pos_embed', 'rcm_encoder.cls_token'}
    
    def forward(self, x, t, y):
        x = self.rcm_encoder.patch_emb(x) #[B,C,H,W] -> [B,N,D]

        omega = t.float()[:, None] * self.rcm_encoder.time_freqs[None,:] #[B, D_en//2]
        time_tokens = torch.cat([omega.cos(), omega.sin()],dim=-1).unsqueeze(1) #[B,1, D_en]

        cls_tokens = repeat(self.rcm_encoder.cls_token, '1 1 d -> B 1 d', B = x.shape[0])
        cls_tokens = cls_tokens + self.y_embedder(y).unsqueeze(1)
        h = torch.cat([cls_tokens,time_tokens, x],dim=1) #[B, N+2, D_en]


        h = h + self.rcm_encoder.pos_embed
        hook_cache = []
        for block in self.rcm_encoder.blocks:
            h = block(h)
            hook_cache.append(h)

        h = self.encoder_to_decoder(self.rcm_encoder.norm(h)) # (B,N+2,D_en) -> (B,N+2, D_de)
        c = time_tokens.squeeze(1) + self.y_embedder(y) #(B,D_de)
        for block, skip in zip(self.blocks, reversed(hook_cache)):
                h = block(h, c, skip)

        h_img = h[:, 2:, :]
        out = self.final_layer(h_img) #(B, 256, p*p*3)
        out = rearrange(out, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)', h=self.img_size//self.patch_size, p1=self.patch_size, p2=self.patch_size)

        return out

def EPG_S_16(**kwargs):
    return EPG(depth=6, dim=768, num_heads=12, patch_size=16, **kwargs)

def EPG_B_16(**kwargs):
    return EPG(depth=12, dim=768, num_heads=12, patch_size=16, **kwargs)

def EPG_XL_16(**kwargs):
    return EPG(depth=12, dim=1584, num_heads=22, patch_size=16, **kwargs)

def EPG_XXL_16(**kwargs):
    return EPG(depth=12, dim=1920, num_heads=12, patch_size=16, **kwargs)

def EPG_L_16(**kwargs):
    return EPG(depth=16,  dim=1024, num_heads=16, patch_size=16, **kwargs)




EPG_models = {
    "EPG-B/16": EPG_B_16,
    "EPG-S/16": EPG_S_16,
    "EPG-L/16": EPG_L_16,
    "EPG-XL/16": EPG_XL_16,
}