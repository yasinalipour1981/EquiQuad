"""Special functions with derivatives for torch."""
import torch
from scipy.special import exp1


class _E1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.from_numpy(exp1(x.detach().numpy()))

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return -g * torch.exp(-x) / x


expint1 = _E1.apply
