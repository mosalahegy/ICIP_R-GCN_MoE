import torch
import torch.nn.functional as F


def entropy_penalty(gamma: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = gamma.clamp_min(eps)
    return (-(p * p.log()).sum(dim=1)).mean()


def supervised_loss(yhat: torch.Tensor, y: torch.Tensor, delta: float) -> torch.Tensor:
    return F.huber_loss(yhat, y, delta=delta)
