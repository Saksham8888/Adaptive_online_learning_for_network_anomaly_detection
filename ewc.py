"""
Elastic Weight Consolidation (diagonal Fisher approximation).
Prevents catastrophic forgetting during continual retraining
by penalising large changes to important parameters.
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CONFIG


class EWC:

    def __init__(self, model: nn.Module, lam: float = CONFIG["ewc_lambda"]):
        self.lam = lam
        self.fisher: Dict[str, torch.Tensor] = {}
        self.star: Dict[str, torch.Tensor] = {}     # optimal params snapshot

    # ──────────── Fisher estimation ────────────

    def update(self, model: nn.Module, loader, device: str):
        """Re-estimate diagonal Fisher on the given data loader."""
        model.eval()
        self.fisher = {
            n: torch.zeros_like(p) for n, p in model.named_parameters()
        }
        self.star = {
            n: p.data.clone() for n, p in model.named_parameters()
        }

        total = 0
        for batch in loader:
            batch = batch.to(device)
            model.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch, batch.edge_attr)
            loss = F.nll_loss(F.log_softmax(logits, 1), logits.argmax(1))
            loss.backward()
            for n, p in model.named_parameters():
                if p.grad is not None:
                    self.fisher[n] += (p.grad.data ** 2) * batch.num_graphs
            total += batch.num_graphs

        for n in self.fisher:
            self.fisher[n] /= max(total, 1)

    # ──────────── penalty ────────────

    def penalty(self, model: nn.Module) -> torch.Tensor:
        device = next(model.parameters()).device
        loss = torch.tensor(0.0, device=device)
        if not self.fisher:
            return loss
        for n, p in model.named_parameters():
            if n in self.fisher:
                loss = loss + (self.fisher[n] * (p - self.star[n]) ** 2).sum()
        return self.lam * loss