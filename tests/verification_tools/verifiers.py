from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass 
from typing import Literal, TypeAlias, Self

import torch
from torch import nn

Coord = tuple[int, int]
Size = tuple[int, int]
AlgorithmName: TypeAlias = Literal["lirpa", "abcrown", "milp"]


@dataclass(frozen=True)
class PatchSpec:
    """Element-wise perturbation bounds [lb, ub] for an RGB image in [0, 1]."""
    lb: torch.Tensor  # shape (1, C, H, W) or (C, H, W)
    ub: torch.Tensor  # shape (1, C, H, W) or (C, H, W)

    @classmethod
    def from_patch(
        cls,
        image: torch.Tensor,
        top_left: Coord,
        patch_size: Size,
        epsilon: float = 1.0,
    ) -> Self:
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"Expected RGB image of shape (3, H, W), got {tuple(image.shape)}.")
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}.")

        r0, c0 = top_left
        h, w = patch_size
        _, img_h, img_w = image.shape
        r1, c1 = min(r0 + h, img_h), min(c0 + w, img_w) # does not throw an error if the patch reaches the edges.
        r0, c0 = max(r0, 0), max(c0, 0)

        lb = image.clone()
        ub = image.clone()
        if r0 < r1 and c0 < c1:
            # epsilon=1.0 -> full [0.0, 1.0] range inside the patch
            lb[:, r0:r1, c0:c1] = torch.clamp(image[:, r0:r1, c0:c1] - epsilon, 0.0, 1.0)
            ub[:, r0:r1, c0:c1] = torch.clamp(image[:, r0:r1, c0:c1] + epsilon, 0.0, 1.0)

        return cls(lb=lb.unsqueeze(0), ub=ub.unsqueeze(0))


@dataclass(frozen=True)
class VerificationResult:
    status: Literal["verified", "violated", "unknown"]
    details: dict | None = None


class VerificationBackend(ABC):
    @abstractmethod
    def verify(self, model: nn.Module, spec: PatchSpec) -> VerificationResult:
        """Verify patch invariance/property on `model` given element-wise bounds `spec`."""


class LiRPABackend(VerificationBackend):
    def verify(self, model: nn.Module, spec: PatchSpec) -> VerificationResult:
        # TODO: Wire up auto_LiRPA BoundedModule + compute_bounds here
        # e.g., lb, ub = bounded_model.compute_bounds(x=(spec.lb,), ...)
        raise NotImplementedError("Connect auto_LiRPA here")


class AlphaBetaCROWNBackend(VerificationBackend):
    def verify(self, model: nn.Module, spec: PatchSpec) -> VerificationResult:
        # TODO: Wire up alpha-beta-CROWN config / solver invocation here
        raise NotImplementedError("Connect alpha-beta-CROWN here")


class MILPBackend(VerificationBackend):
    def verify(self, model: nn.Module, spec: PatchSpec) -> VerificationResult:
        # TODO: Encode network + ReLU constraints + patch bounds into MILP solver
        raise NotImplementedError("Connect MILP solver here")


_BACKENDS: dict[str, Callable[[], VerificationBackend]] = {
    "lirpa": LiRPABackend,
    "abcrown": AlphaBetaCROWNBackend,
    "milp": MILPBackend,
}


def register_backend(name: str, factory: Callable[[], VerificationBackend]) -> None:
    """Register here a new user-defined verification algorithm"""
    _BACKENDS[name] = factory


class Verifier:
    def __init__(self, model: nn.Module, device: str | torch.device = "cpu") -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self._instances: dict[str, VerificationBackend] = {}

    def _get_backend(self, algorithm: str) -> VerificationBackend:
        if algorithm not in _BACKENDS:
            raise ValueError(f"Unknown algorithm {algorithm!r}. Available: {list(_BACKENDS)}")
        if algorithm not in self._instances:
            self._instances[algorithm] = _BACKENDS[algorithm]()
        return self._instances[algorithm]

    def verify(
        self,
        image: torch.Tensor,
        top_left: Coord,
        patch_size: Size,
        epsilon: float = 1.0,
        algorithm: AlgorithmName | str = "lirpa",
    ) -> VerificationResult:
        spec = PatchSpec.from_patch(
            image=image.to(self.device),
            top_left=top_left,
            patch_size=patch_size,
            epsilon=epsilon,
        )
        backend = self._get_backend(algorithm)
        with torch.no_grad():
            return backend.verify(self.model, spec)


def verify(
    model: nn.Module,
    image: torch.Tensor,
    top_left: Coord,
    patch_size: Size,
    epsilon: float = 1.0,
    algorithm: AlgorithmName | str = "lirpa",
    device: str | torch.device = "cpu",
) -> VerificationResult:
    """Convenience function matching the stateless call signature."""
    v = Verifier(model=model, device=device)
    return v.verify(
        image=image,
        top_left=top_left,
        patch_size=patch_size,
        epsilon=epsilon,
        algorithm=algorithm,
    )
