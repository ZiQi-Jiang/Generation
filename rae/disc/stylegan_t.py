import torch
import torch.nn as nn
import torch.nn.utils.spectral_norm as spectral_norm
import torch.nn.functional as F
from models.dinov2 import ViT
from einops import rearrange, repeat
# StyleGan-T:https://arxiv.org/pdf/2301.09515
class DiscriminatorHead(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=384 ):
        super().__init__()
        self.conv1_in = nn.Sequential(spectral_norm(nn.Conv1d(in_dim, hidden_dim, kernel_size=1)), nn.GroupNorm(hidden_dim,hidden_dim,eps=1e-6), nn.LeakyReLU(0.2, inplace=True))
        self.conv9 = nn.Sequential(spectral_norm(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=9, padding=4, padding_mode='circular')),nn.GroupNorm(hidden_dim,hidden_dim,eps=1e-6), nn.LeakyReLU(0.2, inplace=True))
        self.conv1_out = nn.Sequential(spectral_norm(nn.Conv1d(hidden_dim, 1, kernel_size=1)))

    def forward(self, x):
        # x: (B,N,D)
        x = rearrange(x, 'b n d -> b d n')
        h = self.conv1_in(x)
        h = (h + self.conv9(h)) * (2 ** -0.5)
        out = self.conv1_out(h) #(B,1,N)
        out = rearrange(out, 'b 1 n -> b (1 n)')
        return out


class DinoDiscriminator(nn.Module):
    def __init__(self,):
        super().__init__()
        dim=384
        self.backbone = ViT(img_size=224, patch_size=8, dim=dim, depth=12, num_heads=6, drop_path_rate=0.0) #Typical DINO-S/8
        del self.backbone.head

        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        self.register_buffer('mean', mean.reshape(1,3,1,1))
        self.register_buffer('std', std.reshape(1,3,1,1))
        
        state = torch.load('./data/official_ckpts/dino_vit_small_patch8_224.pth', map_location="cpu", weights_only=True) 
        weights = {}
        for key, value in state.items():
            if key.endswith(".attn.qkv.bias"):
                value = value.clone()
                value[dim:2 * dim].zero_()  # 官方会把 K bias 置零
            key = key.replace("patch_embed.proj.", "patch_emb.conv.")
            weights[key.replace(".mlp.", ".ffn.")] = value
        self.backbone.load_state_dict(weights, strict=True)
        self.backbone.eval().requires_grad_(False)
        self.heads = nn.ModuleList(DiscriminatorHead(dim) for _ in range(5))

    def forward(self, x):
        x = F.interpolate(x, (224, 224), mode='bilinear', align_corners=False)
        x = (x + 1)/2 # [-1, 1] -> [0, 1]
        x = self.backbone.patch_emb( (x - self.mean) / self.std) 
        B,N,D=x.shape
        cls = repeat(self.backbone.cls_token, '1 1 d -> B 1 d', B=B)
        x = torch.cat([cls, x], dim=1) + self.backbone.pos_embed

        features = []
        # features.append(x[:,1:]) # after tokenize
        for i,block in enumerate(self.backbone.blocks):
            x = block(x)
            if i in (2, 5, 8, 11):
                features.append(x[:, 1:])
        features.insert(0, x[:, 1:])
        logits = []
        for i in range(len(features)):
            logits.append(self.heads[i](features[i])) #(B,N)
        logits = torch.cat(logits,dim=1) #(B,5N)
        return logits

    
    # def discriminator_loss(logits_fake, logits_real):
    #     real = F.relu(1 - logits_real.float()).mean()
    #     fake = F.relu(1 + logits_fake.float()).mean()
    #     return 0.5 * ( fake + real)
    
        