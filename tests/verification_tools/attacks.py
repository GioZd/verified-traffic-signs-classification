from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch 
from torch import nn 


from .verifiers import PatchSpec 


@dataclass 
class AttackResult: 
    success: bool
    adversarial: torch.Tensor | None   # (C, H, W), inside [lb, ub], misclassified
    best_margin: float                 # lowest margin seen; <= 0 means misclassified
    name: str


def margin(logits: torch.Tensor, target: int) -> torch.Tensor:
    """logit_target - max_{k != target} logit_k, per sample. Negative => misclassified."""
    other = logits.clone()
    other[:, target] = float("-inf")
    return logits[:, target] - other.max(dim=1).values

def _box(spec: PatchSpec) -> tuple[torch.Tensor, torch.Tensor]:
    lb, ub = spec.lb, spec.ub
    return (lb if lb.ndim == 4 else lb[None]), (ub if ub.ndim == 4 else ub[None])


@torch.no_grad()
def _confirm(model: nn.Module, x: torch.Tensor, target: int) -> bool:
    """Single-image forward pass: the only thing that decides 'Falsified'."""
    return int(model(x[None]).argmax(dim=1)) != target


class PatchAttack(ABC):
    @abstractmethod
    def __call__(self, model: nn.Module, spec: PatchSpec, target: int) -> AttackResult: ...


class RandomSearchAttack(PatchAttack):
    """Cheap baseline: random points and random vertices of the box."""
    def __init__(self, n_samples: int = 256, seed: int = 0) -> None:
        self.n, self.seed = n_samples, seed

    @torch.no_grad()
    def __call__(self, model, spec, target):
        assert not model.training, "model must be in eval() mode"
        lb, ub = _box(spec)
        g = torch.Generator(device=lb.device).manual_seed(self.seed)
        u = torch.rand(self.n, *lb.shape[1:], generator=g, device=lb.device)
        x = lb + u * (ub - lb)
        h = self.n // 2
        x[:h] = torch.where(u[:h] > 0.5, ub, lb)          # first half: vertices
        logits = model(x)
        m = margin(logits, target)
        bad = (logits.argmax(1) != target).nonzero().flatten()
        for i in bad.tolist():
            if _confirm(model, x[i], target):
                return AttackResult(True, x[i].clone(), float(m.min()), "random")
        return AttackResult(False, None, float(m.min()), "random")


class PGDAttack(PatchAttack):
    """Signed-gradient descent on the margin, projected onto [lb, ub].
    The step is relative to the box width, so it works for any epsilon.
    Restart 0 = box centre, then vertices, then uniform points."""
    
    def __init__(self, steps: int = 40, restarts: int = 16,
                 rel_step: float = 0.1, seed: int = 0) -> None:
        self.steps, self.restarts, self.rel_step, self.seed = steps, restarts, rel_step, seed

    def __call__(self, model, spec, target):
        assert not model.training, "model must be in eval() mode"
        lb, ub = _box(spec)
        width = ub - lb
        g = torch.Generator(device=lb.device).manual_seed(self.seed)
        R = self.restarts
        u = torch.rand(R, *lb.shape[1:], generator=g, device=lb.device)
        x = lb + u * width
        x[0] = ((lb + ub) / 2)[0]
        k = max(1, R // 3)
        x[1:1 + k] = torch.where(u[1:1 + k] > 0.5, ub, lb)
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
        return AttackResult(False, None, best, "pgd")


DEFAULT_ATTACKS: tuple[PatchAttack, ...] = (RandomSearchAttack(), PGDAttack())
