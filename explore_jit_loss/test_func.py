import torch
import torch.nn.functional as F
from einops import rearrange, repeat


def build_test_func(test_func_type, device, seed=0):
    kernels = {
        'identity': torch.tensor([
            [0., 0., 0.],
            [0., 1., 0.],
            [0., 0., 0.]
        ]) / 1.0,

        'highboost_lap4': torch.tensor([
            [0., -2., 0.],
            [-2., 9., -2.],
            [0., -2., 0.]
        ]) / 97**0.5,

        'highboost_grad_x': torch.tensor([
            [0., 0., 0.],
            [0., 3., -2.],
            [0., 0., 0.]
        ]) / 13**0.5,

        'highboost_grad_y': torch.tensor([
            [0., 0., 0.],
            [0., 3., 0.],
            [0., -2., 0.]
        ]) / 13**0.5,
    }

    if test_func_type == 'grad':
        K = torch.stack([
            kernels['highboost_grad_x'],
            kernels['highboost_grad_y']
        ])
    elif test_func_type == 'random':
        K = torch.stack([
            kernels['identity'],
            kernels['highboost_lap4'],
            kernels['highboost_grad_x'],
            kernels['highboost_grad_y'],
        ])
    else:
        K = kernels[test_func_type][None]

    K = rearrange(K, 'num_func h w -> num_func 1 h w').to(device)
    rng = torch.Generator(device=device).manual_seed(seed)

    def test_func(x):
        B, C, H, W = x.shape
        x = F.pad(x.float(), (1, 1, 1, 1), mode='reflect')

        if len(K) == 1:
            return F.conv2d(x, repeat(K, '1 1 h w -> c 1 h w', c=C), groups=C)

        ids = torch.randint(len(K), (B,), device=device, generator=rng)
        weight = K[ids].repeat_interleave(C, dim=0)

        x = rearrange(x, 'b c h w -> 1 (b c) h w')
        x = F.conv2d(x, weight, groups=B * C)

        return rearrange(x, '1 (b c) h w -> b c h w', b=B)

    return test_func