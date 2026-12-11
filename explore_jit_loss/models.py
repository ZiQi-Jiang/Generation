import torch
import torch.nn as nn
import torch.nn.functional as F
import math 
from einops import rearrange, repeat
from models.utils import RMSNorm, Attention, VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed



def modulate(x, shift, scale):
    """"
    x: (B, N, D)
    shift, scale: (B,D)
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
# class BottleneckPatchEmbed(nn.Module):
#     """
#     Patchify image to token. (B, 3, H, W) => (B, num_patches, p*p*3)
#     """
#     def __init__(self, img_size, patch_size, in_chanels, pca_dim, embed_dim, bias):
#         super().__init__()
#         self.img_size = img_size
#         self.patch_size = patch_size
#         self.num_patches = (img_size // patch_size)**2
        
#         self.proj1 = nn.Conv2d(in_channels=in_chanels, out_channels=pca_dim, kernel_size=patch_size,stride=patch_size,bias=False) # pca_dim is the bottleneck dimmension
#         self.proj2 = nn.Conv2d(in_channels=pca_dim, out_channels=embed_dim,kernel_size=1, stride=1,bias=bias) 
#         # in typical vit, only one conv layer, no dimension change.

#     def forward(self,x):
#         B,C,H,W = x.shape
#         x = self.proj2(self.proj1(x)) #(B,p*p*3, p, p)
#         x = rearrange(x, 'b c p1 p2 -> b (p1 p2) c') # (B, num_patches, hidden_size)
#         return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size, in_chanels, embed_dim):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size)**2
        
        self.proj = nn.Linear(patch_size * patch_size * in_chanels, embed_dim)

    def forward(self,x):
        x = rearrange(x, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=self.patch_size, p2=self.patch_size)
        x = self.proj(x)
        return x


# Replace Mlp in sit with SwiGLUFFN
class SwiGLUFFN(nn.Module):
    def __init__(self, hidden_size, mlp_hidden_size):
        super().__init__()
        mlp_hidden_size = int(mlp_hidden_size * 2 / 3) # same FLOPs as MLP
        self.w12 = nn.Linear(hidden_size, mlp_hidden_size*2)
        self.w3 = nn.Linear(mlp_hidden_size, hidden_size)
    
    def forward(self, x):
        x1,x2 = self.w12(x).chunk(2, dim=-1)
        x = F.silu(x1) * x2
        x = self.w3(x)
        return x


class TimestepEmbedder(nn.Module):
    """
    Embed scalar timestep (B,) to vector representations (B, D).
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size,hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size,hidden_size)
        )
        self.frequency_embedding_size = frequency_embedding_size
    
    @staticmethod
    def timestep_embedding(t,frequency_embedding_size, max_period=10000):
        """
        map  t:(B, ) to positional embedding  (B, freqency_embedding_size)
        """
        half = frequency_embedding_size // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32)/half).to(t.device) #(half,)
        args = t[:,None] * freqs[None]  #(B,half)
        embedding = torch.cat([torch.cos(args), torch.sin(args)],dim=-1)
        return embedding
    
    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb
    

class LabelEmbedder(nn.Module):
    """
    Label (B,) to vector (B, D) using dictionary.
    deal with the dropout in train.py, more elegant than sit.
    """
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_table = nn.Embedding(num_classes+1, hidden_size)
    
    def forward(self, labels):
        embeddings =  self.embedding_table(labels)
        return embeddings

# actually i think this can be replaced with SwiGLUFFN.
class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size*patch_size*out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size*2)
        )
    
    @torch.compile
    def forward(self, x, c):
        """
        x: (B, N, D)
        c: (B, D)
        """
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1) # (B,N)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class JiTBlock(nn.Module):
    def __init__(self, hidden_size,num_heads,mlp_ration):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.attn = Attention(dim=hidden_size,num_heads=num_heads,qkv_bias=True,qk_norm=True)
        self.mlp = SwiGLUFFN(hidden_size=hidden_size,mlp_hidden_size=int(mlp_ration * hidden_size))
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size * 6)
        )
    
    @torch.compile
    def forward(self, x, c, feat_rope=None):
        """
        x: (B, N, D)
        c: (B, D)
        output: (B, N, D)
        """
        # each is (B,D)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)

        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))

        return x

class CleanJiT(nn.Module):
    def __init__(self, input_size, mlp_ratio, in_channels, num_classes,  depth, hidden_size,  num_heads,   patch_size):
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.num_classes = num_classes
        # time and condition embedder
        self.t_embedder = TimestepEmbedder(hidden_size=hidden_size)
        self.y_embedder = LabelEmbedder(num_classes=num_classes, hidden_size=hidden_size)

        # patchify: image -> token
        self.x_embedder = PatchEmbed(img_size=input_size, patch_size=patch_size, in_chanels=in_channels,  embed_dim=hidden_size)
        
        # fixed positional embeddings
        self.num_patches = ( input_size // patch_size)**2
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size), requires_grad=False)


        # rope
        half_rope_dim = hidden_size // num_heads // 2
        seq_len = input_size // patch_size
        self.feat_rope = VisionRotaryEmbeddingFast(half_dim=half_rope_dim, pt_seq_len=seq_len, num_cls_token=0)


        #TODO: for JiT-H/G, add proj_drop in the middle block
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size=hidden_size, num_heads=num_heads, mlp_ration=mlp_ratio) for i in range(depth)
        ])


        self.final_layer = FinalLayer(hidden_size=hidden_size, patch_size=patch_size, out_channels=in_channels)
        # self.inter_conv = nn.Conv2d(3,3,kernel_size=3, padding=1) # (B, C, H, W) -> (B, C, H, W), only add inter-patch information
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))


        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        # nn.init.constant_(self.inter_conv.weight, 0)
        # nn.init.constant_(self.inter_conv.bias, 0)

    def unpatchify(self, x):
        # x: (B, N, D)
        # output: (B, C, H, W)
        h, w = self.input_size // self.patch_size, self.input_size // self.patch_size
        x = rearrange(x, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)', h=h, w=w, p1 = self.patch_size, p2 = self.patch_size)
        return x


    def forward(self, x, t, y):
        # x: (B, C, H, W)
        # t: (B, )float
        # y: (B,) int
        # output: (B, C, H, W)


        t_emb = self.t_embedder(t) # (B,D)
        y_emb = self.y_embedder(y) # (B,D)
        c = t_emb + y_emb

        x = self.x_embedder(x) # (B,N,D), bottleck layer that will compress information.
        x += self.pos_embed

        for i, block in enumerate(self.blocks):
            x = block(x, c, feat_rope=self.feat_rope )


        x = self.final_layer(x, c) # (B, N, D)
        output = self.unpatchify(x) # (B, 768, 16, 16)



        # output = rearrange(output, 'b (p1 p2 c) h w -> b c (h p1) (w p2)', p1=16, p2=16)

        # output = output + self.inter_conv(output)

        # output = rearrange(output, 'b c (h p1) (w p2) -> b (p1 p2 c) h w', p1=16, p2=16)
        return output
    



