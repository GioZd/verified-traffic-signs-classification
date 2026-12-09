from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass 
from typing import Literal, TypeAlias, Self

import os
import subprocess
import tempfile
from pathlib import Path

import torch
from torch import nn

from auto_LiRPA import BoundedModule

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
    def verify(self, model: nn.Module, spec: PatchSpec, target: int) -> VerificationResult:
        """Prove argmax(model(x)) == target for all x in [spec.lb, spec.ub]. """
         


def _margin_matrix(target: int, num_classes: int, device) -> torch.Tensor:
    """C of shape (1, K-1, K): row r computes logit_target - logit_k, for each k != target."""
    others = torch.tensor([k for k in range(num_classes) if k != target], device=device)
    rows = torch.arange(num_classes - 1, device=device)
    C = torch.zeros(1, num_classes - 1, num_classes, device=device)
    C[0, rows, target] = 1.0
    C[0, rows, others] = -1.0
    return C

class LiRPABackend(VerificationBackend):
    """Incomplete verifier: 'verified' or 'unknown', never 'violated' (leave that to the attacks).
    method: 'CROWN' (fast), 'alpha-CROWN' (tighter, optimizes slopes with gradients)."""

    def __init__(self, method: str = "CROWN", 
                iterations: int = 20, 
                lr_alpha: float = 0.1) -> None:
        
        self.method = method
        self.iterations = iterations
        self.lr_alpha = lr_alpha
        self._bounded: dict[int, BoundedModule] = {}   # one BoundedModule per model, reused across images

    def _get_bounded(self, model: nn.Module, x: torch.Tensor):
        key = id(model)

        if key not in self._bounded:
            self._bounded[key] = BoundedModule(
                model,
                torch.zeros_like(x),
                device=str(x.device),
            )

        return self._bounded[key]    


    def verify(self, model: nn.Module, spec: PatchSpec, target: int) -> VerificationResult:
        
        from auto_LiRPA import BoundedTensor
        from auto_LiRPA.perturbations import PerturbationLpNorm

        lb, ub = spec.lb, spec.ub
        if lb.ndim == 3:
            lb, ub = lb.unsqueeze(0), ub.unsqueeze(0)
        x = (lb + ub) / 2
        bm = self._get_bounded(model, x)

        with torch.no_grad():
            num_classes = model(x).shape[1]
        C = _margin_matrix(target, num_classes, x.device)

        ptb = PerturbationLpNorm(norm=float("inf"), x_L=lb, x_U=ub)
        bx = BoundedTensor(x, ptb)
        margin_lb, _ = bm.compute_bounds(x=(bx,), C=C, method=self.method)  # (1, K-1)
        worst = float(margin_lb.min())

        return VerificationResult(
            status="verified" if worst > 0 else "unknown",
            details={"method": self.method, "worst_margin_lb": worst},
        )

class AlphaBetaCROWNBackend(VerificationBackend):
    def __init__(self, timeout: float = 60.0, device: str = "cpu", abcrown_dir: str | None = None) -> None:
        self.timeout = timeout
        self.device = device
        self.dir = Path(abcrown_dir or os.environ.get("ABCROWN_DIR", ""))
        if not (self.dir / "abcrown.py").exists():
            raise FileNotFoundError("Set ABCROWN_DIR to alpha-beta-CROWN/complete_verifier")

    @staticmethod
    def _write_vnnlib(path: Path, lb: torch.Tensor, ub: torch.Tensor, target: int, K: int) -> None:
        lb, ub = lb.flatten().tolist(), ub.flatten().tolist() # type: ignore
        lines = [f"(declare-const X_{i} Real)" for i in range(len(lb))]
        lines += [f"(declare-const Y_{k} Real)" for k in range(K)]
        for i, (l, u) in enumerate(zip(lb, ub)):
            lines += [f"(assert (>= X_{i} {l:.8f}))", f"(assert (<= X_{i} {u:.8f}))"]
        # the *unsafe* region: some other class scores at least as high as the target
        bad = " ".join(f"(and (>= Y_{k} Y_{target}))" for k in range(K) if k != target)
        lines.append(f"(assert (or {bad}))")
        path.write_text("\n".join(lines))

    def verify(self, model: nn.Module, spec: PatchSpec, target: int) -> VerificationResult:
        lb, ub = spec.lb, spec.ub
        if lb.ndim == 3:
            lb, ub = lb.unsqueeze(0), ub.unsqueeze(0)
        x = ((lb + ub) / 2).cpu()
        model = model.cpu().eval()
        with torch.no_grad():
            K = model(x).shape[1]

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            onnx, vnn, res = tmp / "m.onnx", tmp / "p.vnnlib", tmp / "res.txt"
            torch.onnx.export(model, x, str(onnx), opset_version=12, input_names=["x"], output_names=["y"])
            self._write_vnnlib(vnn, lb.cpu(), ub.cpu(), target, K)
            cmd = ["python", "abcrown.py", "--onnx_path", str(onnx), "--vnnlib_path", str(vnn),
                   "--timeout", str(self.timeout), "--results_file", str(res), "--device", self.device]
            try:
                subprocess.run(cmd, cwd=self.dir, capture_output=True, text=True, timeout=self.timeout + 60)
            except subprocess.TimeoutExpired:
                return VerificationResult("unknown", {"reason": "subprocess timeout"})
            out = res.read_text().strip() if res.exists() else ""

        # check "unsafe" first: it also contains the substring "safe"
        if out.startswith("unsafe"):
            return VerificationResult("violated", {"raw": out})
        if out.startswith("safe"):
            return VerificationResult("verified", {"raw": out})
        return VerificationResult("unknown", {"raw": out or "no result file"})



class MILPBackend(VerificationBackend):
    def verify(self,
               model: nn.Module, 
               spec: PatchSpec,
               target: int) -> VerificationResult:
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
        target:int,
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
        return self._get_backend(algorithm).verify(self.model, spec, target)



def verify(
    model: nn.Module,
    image: torch.Tensor,
    target: int,
    top_left: Coord,
    patch_size: Size,
    epsilon: float = 1.0,
    algorithm: AlgorithmName | str = "lirpa",
    device: str | torch.device = "cpu",
) -> VerificationResult:
    """Convenience function matching the stateless call signature."""
    return Verifier(model=model, device=device).verify(
        image=image, target=target, top_left=top_left,
        patch_size=patch_size, epsilon=epsilon, algorithm=algorithm,
    )

