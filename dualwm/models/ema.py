"""Exponential moving average of the trainable parameters (one shard per rank under FSDP)."""
from __future__ import annotations

from collections.abc import Iterable

import torch


class EMAModuleWrapper:
    def __init__(self, parameters: Iterable[torch.nn.Parameter], decay: float = 0.9999, device=None):
        self.ema_parameters = [p.clone().detach().to(device) for p in parameters]
        self.decay = decay
        self.device = device

    def get_current_decay(self, step) -> float:
        """The decay ramps up as min((1 + s) / (10 + s), decay)."""
        return min((1 + step) / (10 + step), self.decay)

    @torch.no_grad()
    def step(self, parameters: Iterable[torch.nn.Parameter], step):
        one_minus_decay = 1 - self.get_current_decay(step)
        for e, p in zip(self.ema_parameters, list(parameters), strict=True):
            if p.requires_grad:
                if e.device == p.device:
                    e.add_(one_minus_decay * (p - e))
                else:
                    d = p.detach().to(e.device)
                    d.sub_(e).mul_(one_minus_decay)
                    e.add_(d)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "ema_parameters": self.ema_parameters}

    def load_state_dict(self, state_dict: dict) -> None:
        self.decay = self.decay if self.decay else state_dict.get("decay", self.decay)
        self.ema_parameters = [p.to(self.device) for p in state_dict["ema_parameters"]]
