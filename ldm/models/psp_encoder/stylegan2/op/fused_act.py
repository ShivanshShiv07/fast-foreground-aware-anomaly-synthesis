import torch
from torch import nn
from torch.nn import functional as F

# Mocking the fused op for CPU/Mac support
class FusedLeakyReLU(nn.Module):
    def __init__(self, channel, negative_slope=0.2, scale=2 ** 0.5):
        super().__init__()

        self.bias = nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, input):
        return fused_leaky_relu(input, self.bias, self.negative_slope, self.scale)


def fused_leaky_relu(input, bias, negative_slope=0.2, scale=2 ** 0.5):
    if input.ndim == 4:
        # [B, C, H, W]
        bias_shape = (1, -1, 1, 1)
    elif input.ndim == 2:
        # [B, C]
        bias_shape = (1, -1)
    else:
        # Fallback or [B, C, L]
        # Assuming channel is dim 1
        bias_shape = (1, input.shape[1]) + (1,) * (input.ndim - 2)
    
    bias = bias.view(*bias_shape)
    return F.leaky_relu(input + bias, negative_slope=negative_slope) * scale
