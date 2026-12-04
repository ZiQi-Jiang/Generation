import torch
import numpy as np
from tqdm import tqdm
from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Lambda, PILToTensor
from torch.utils.data import DataLoader
from torch_fidelity.utils import create_feature_extractor
from torch_fidelity.metric_fid import fid_features_to_statistics
from models.utils import center_crop_arr

# 1. 准备 ImageNet-224 训练集
dataset = ImageFolder(
    './data/imagenet/images/train',
    transform=Compose([
        Lambda(lambda img: center_crop_arr(img, 224)),
        PILToTensor(),
    ])
)

dataloader = DataLoader(
    dataset,
    batch_size=128,
    num_workers=16,
    shuffle=False,
    pin_memory=True,
)

# 2. 加载 FID 使用的 Inception-V3
model = create_feature_extractor(
    'inception-v3-compat', ['2048'], cuda=True
)

# 3. 提取所有图片的特征
features = []

with torch.no_grad():
    for x, _ in tqdm(dataloader):
        x = x.cuda(non_blocking=True)
        features.append(model(x)[0].cpu())

features = torch.cat(features, dim=0)

# 4. 计算均值和协方差
stats = fid_features_to_statistics(features)

# 5. 保存
np.savez('./data/jit_in224_stats.npz', **stats)