from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class AverageMeter:
    val: float = 0.0
    avg: float = 0.0
    sum: float = 0.0
    count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        self.val = float(value)
        self.sum += float(value) * n
        self.count += int(n)
        self.avg = self.sum / max(1, self.count)


@torch.no_grad()
def top1_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Return top-1 accuracy in [0,1]."""
    pred = torch.argmax(logits, dim=1)
    correct = (pred == targets).sum().item()
    return correct / max(1, targets.numel())


@torch.no_grad()
def softmax_max_prob(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    return probs.max(dim=1).values


