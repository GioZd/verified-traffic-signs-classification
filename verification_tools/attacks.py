from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch 
import torch.nn.functional as F
from torch import nn 

from verification_tools import PatchSpec 


@dataclass 
class AttackResult: 
    success: bool
    adversarial: torch.Tensor | None   # (C, H, W), inside [lb, ub], misclassified
    best_margin: float                 # lowest margin seen; < 0 means misclassified
    name: str


def margin(logits: torch.Tensor, target: int) -> torch.Tensor:
    """logit_target - max_{k != target} logit_k, per sample. Negative => misclassified."""
    other = logits.clone()
    other[:, target] = float("-inf") # this is to avoid comparison with the original class
    return logits[:, target] - other.max(dim=1).values


def _box(spec: PatchSpec) -> tuple[torch.Tensor, torch.Tensor]:
    lb, ub = spec.lb, spec.ub
    assert lb.ndim in [3,4] and ub.ndim in [3,4]
    return (
        (lb if lb.ndim == 4 else lb.unsqueeze(0)), 
        (ub if ub.ndim == 4 else ub.unsqueeze(0))
    )


@torch.no_grad()
def _confirm(model: nn.Module, x: torch.Tensor, target: int) -> bool:
    """Single-image forward pass: the only thing that decides 'Falsified'."""
    return int(model(x.unsqueeze(0)).argmax(dim=1)) != target


class PatchAttack(ABC):
    @abstractmethod
    def __call__(self, model: nn.Module, spec: PatchSpec, target: int) -> AttackResult: ...


class RandomSearchAttack(PatchAttack):
    """Cheap baseline: random points and random vertices of the box."""
    def __init__(self, n_samples: int = 256, seed: int = 0) -> None:
        self.n = n_samples
        self.seed = seed

    @torch.no_grad()
    def __call__(self, model: nn.Module, spec: PatchSpec, target: int) -> AttackResult:
        assert not model.training, "model must be in eval() mode"
        lb, ub = _box(spec)
        g = torch.Generator(device=lb.device).manual_seed(self.seed)
        u = torch.rand(self.n, *lb.shape[1:], generator=g, device=lb.device)
        x = lb + u * (ub - lb)  # x has shape (n, B, H, W), and are random variation of the same image
        h = self.n // 2
        x[:h] = torch.where(u[:h] > 0.5, ub, lb)          # first half: pushes to the edges of the box
        logits = model(x)
        m = margin(logits, target)

        # bad = (logits.argmax(1) != target).nonzero().flatten()
        # for i in bad.tolist():
        #     if _confirm(model, x[i], target):
        #         return AttackResult(True, x[i].clone(), float(m.min()), "random")
        # return AttackResult(False, None, float(m.min()), "random")

        best_idx = int(m.argmin().item())
        best_margin = float(m[best_idx].item())

        if best_margin < 0 and _confirm(model, x[best_idx], target):
            return AttackResult(True, x[best_idx].clone(), best_margin, "random")

        return AttackResult(False, None, best_margin, "random")
    

# NOT USED
class MarginPGDAttack(PatchAttack):
    """Signed-gradient descent on the margin, projected onto [lb, ub].
    The step is relative to the box width, so it works for any epsilon.
    Restart 0 = box centre, then vertices, then uniform points."""
    
    def __init__(self, steps: int = 40, restarts: int = 16,
                 rel_step: float = 0.1, seed: int = 0) -> None:
        self.steps = steps
        self.restarts = restarts
        self.rel_step = rel_step
        self.seed = seed

    def __call__(self, model, spec, target):
        assert not model.training, "model must be in eval() mode"
        lb, ub = _box(spec)
        width = ub - lb
        g = torch.Generator(device=lb.device).manual_seed(self.seed)
        R = self.restarts
        u = torch.rand(R, *lb.shape[1:], generator=g, device=lb.device)
        x = lb + u * width # (R, C, H, W)
        x[0] = ((lb + ub) / 2)[0] # first attack starts from a deterministic point
        k = max(1, R // 3) 
        x[1:1 + k] = torch.where(u[1:1 + k] > 0.5, ub, lb) # some attacks start from the edges
        best = float("inf")
        with torch.enable_grad():
            for _ in range(self.steps + 1):
                x = x.detach().requires_grad_(True)
                logits = model(x)
                m = margin(logits, target)
                best = min(best, float(m.min()))
                bad = (logits.argmax(1) != target).nonzero().flatten()
                for i in bad.tolist():
                    if _confirm(model, x[i].detach(), target):
                        return AttackResult(True, x[i].detach().clone(), best, "pgd")
                grad, = torch.autograd.grad(m.sum(), x)
                x = torch.minimum(torch.maximum(x.detach() - self.rel_step * width * grad.sign(), lb), ub)
        return AttackResult(False, None, best, "margin_pgd")


class PGDAttack(PatchAttack):
    """Signed-gradient ascent on cross-entropy loss, projected onto [lb, ub].
    The step is relative to the box width, so it works for any epsilon.
    Restart 0 = box centre, then vertices, then uniform points."""

    def __init__(self, steps: int = 40, restarts: int = 16,
                 rel_step: float = 0.1, seed: int = 0) -> None:
        self.steps = steps
        self.restarts = restarts
        self.rel_step = rel_step
        self.seed = seed

    def __call__(self, model: nn.Module, spec: PatchSpec, target: int):
        assert not model.training, "model must be in eval() mode"
        lb, ub = _box(spec)
        width = ub - lb
        g = torch.Generator(device=lb.device).manual_seed(self.seed)
        R = self.restarts
        u = torch.rand(R, *lb.shape[1:], generator=g, device=lb.device)
        x = lb + u * width  # (R, C, H, W)
        x[0] = ((lb + ub) / 2)[0]  # first attack starts from a deterministic point
        k = max(1, R // 3)
        x[1:1 + k] = torch.where(u[1:1 + k] > 0.5, ub, lb)  # some attacks start from the edges

        targets = torch.full((R,), target, dtype=torch.long, device=x.device)
        best = float("inf")

        # this should save computational resources, 
        # because the attack isn't needed if the margin is
        # negative from the beginning
        # with torch.no_grad():
        #     init_logits = model(x)
        #     init_m = margin(init_logits, target)
        #     best = min(best, float(init_m.min()))
        #     init_bad = (init_logits.argmax(1) != target).nonzero().flatten()
        #     for i in init_bad.tolist():
        #         if _confirm(model, x[i], target):
        #             return AttackResult(True, x[i].clone(), best, "pgd")

        with torch.enable_grad():
            for _ in range(self.steps + 1):
                x = x.detach().requires_grad_(True)
                logits = model(x)
                m = margin(logits, target)
                m = m.detach()
                best = min(best, float(m.min()))

                bad = (logits.argmax(1) != target).nonzero().flatten()
                for i in bad.tolist():
                    if _confirm(model, x[i].detach(), target):
                        return AttackResult(True, x[i].detach().clone(), best, "pgd")

                loss = F.cross_entropy(logits, targets)
                grad, = torch.autograd.grad(loss, x)
                
                x = torch.minimum(
                    torch.maximum(x.detach() + self.rel_step * width * grad.sign(), lb),
                    ub,
                )

        return AttackResult(False, None, best, "pgd")


DEFAULT_ATTACKS: tuple[PatchAttack, ...] = (RandomSearchAttack(), PGDAttack(), MarginPGDAttack())