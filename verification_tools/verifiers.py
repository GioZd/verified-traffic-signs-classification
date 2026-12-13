from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass 
import json
from typing import Literal, TypeAlias, Self
import yaml

import copy
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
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
        self._bounded: dict[int, BoundedModule] = {}  # one BoundedModule per model, reused across images

    def _get_bounded(self, model: nn.Module, x: torch.Tensor):
        key = id(model)
        if key not in self._bounded:
            opts = {}
            if "alpha" in self.method:
                opts["optimize_bound_args"] = {
                    "iteration": self.iterations,
                    "lr_alpha": self.lr_alpha,
                }
            
            private = copy.deepcopy(model).eval()
            bm = BoundedModule(private, torch.zeros_like(x), bound_opts=opts, device=str(x.device))
            bm.eval() 
            model.eval()
            self._bounded[key] = bm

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
        worst = float(margin_lb.min().item())

        return VerificationResult(
            status="verified" if worst > 0 else "unknown",
            details={"method": self.method, "worst_margin_lb": worst},
        )


# NOT USED
class AlphaBetaCROWNBackend(VerificationBackend):
    def __init__(self, timeout: float = 60.0, device: str = "cpu", 
                 abcrown_dir: str | None = None) -> None:
        
        self.timeout = timeout
        self.device = device
        self.dir = Path(abcrown_dir or os.environ.get("ABCROWN_DIR", ""))
        
        if not (self.dir / "abcrown.py").exists():
            raise FileNotFoundError("Set ABCROWN_DIR to alpha-beta-CROWN/complete_verifier")

    @staticmethod
    def _write_vnnlib(path: Path, lb: torch.Tensor, 
                      ub: torch.Tensor, target: int, K: int) -> None:
        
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
            torch.onnx.export(model, (x, ), str(onnx), opset_version=18, input_names=["x"], output_names=["y"])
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


class AlphaBetaCROWN2Backend(VerificationBackend):
    def __init__(
        self,
        timeout: float = 60.0,
        device: str = "cpu",
        abcrown_dir: str | None = None,
    ) -> None:
        self.timeout = timeout
        self.device = device
        self.dir = Path(abcrown_dir or os.environ.get("ABCROWN_DIR", ""))

        if not (self.dir / "abcrown.py").exists():
            raise FileNotFoundError(
                "Set ABCROWN_DIR to alpha-beta-CROWN/complete_verifier"
            )

    @staticmethod
    def _write_vnnlib(
        path: Path, lb: torch.Tensor, ub: torch.Tensor, target: int, num_classes: int
    ) -> None:
        lb_list = lb.flatten().tolist()
        ub_list = ub.flatten().tolist()

        lines = [f"(declare-const X_{i} Real)" for i in range(len(lb_list))]
        lines += [f"(declare-const Y_{k} Real)" for k in range(num_classes)]

        for i, (l_val, u_val) in enumerate(zip(lb_list, ub_list)):
            lines.append(f"(assert (>= X_{i} {l_val:.8f}))")
            lines.append(f"(assert (<= X_{i} {u_val:.8f}))")

        # Property holds if Y_target > Y_k for all k != target.
        # Unsafe region (violation): some other class k satisfies Y_k >= Y_target.
        disjuncts = [
            f"(and (>= Y_{k} Y_{target}))" for k in range(num_classes) if k != target
        ]
        if disjuncts:
            lines.append(f"(assert (or {' '.join(disjuncts)}))")

        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def verify(
        self, model: nn.Module, spec: PatchSpec, target: int
    ) -> VerificationResult:
        lb, ub = spec.lb, spec.ub
        if lb.ndim == 3:
            lb, ub = lb.unsqueeze(0), ub.unsqueeze(0)

        lb_cpu = lb.detach().cpu().float()
        ub_cpu = ub.detach().cpu().float()
        x_mid = ((lb_cpu + ub_cpu) / 2.0)

        # Work on a copy so we never mutate the caller's model or device
        # dm = copy.deepcopy(model).cpu().eval()
        with torch.no_grad():
            num_classes = int(model(x_mid).shape[1])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            onnx_path = tmp_path / "model.onnx"
            vnnlib_path = tmp_path / "spec.vnnlib"
            results_path = tmp_path / "results.txt"
            config_path = tmp_path / "config.yaml"

            torch.onnx.export(
                model,
                (x_mid,), # type: ignore
                str(onnx_path),
                opset_version=18,
                input_names=["x"],
                output_names=["y"],
                dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
                do_constant_folding=True,
            )
            self._write_vnnlib(vnnlib_path, lb_cpu, ub_cpu, target, num_classes)

            cfg = {
                "general": {
                    "device": self.device,
                    "results_file": str(results_path),
                },
                "model": {
                    "onnx_path": str(onnx_path),
                },
                "specification": {
                    "vnnlib_path": str(vnnlib_path),
                },
                "bab": {
                    "timeout": float(self.timeout),
                },
            }
            config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            cmd = [sys.executable, "abcrown.py", "--config", str(config_path)]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=self.dir,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout + 30.0,
                )
            except subprocess.TimeoutExpired:
                return VerificationResult("unknown", {"reason": "subprocess timeout"})

            out = (
                results_path.read_text(encoding="utf-8").strip()
                if results_path.exists()
                else ""
            )

        # Check "unsafe" before "safe" because "unsafe" contains "safe"
        lowered = out.lower()
        if "unsafe" in lowered or lowered.startswith("sat"):
            return VerificationResult("violated", {"raw": out})
        if "safe" in lowered or lowered.startswith("unsat"):
            return VerificationResult("verified", {"raw": out})
        return VerificationResult(
            "unknown",
            {
                "raw": out or "no result file",
                "returncode": proc.returncode,
                "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
            },
        )


# NOT USED
class MILPBackend(VerificationBackend):

    def __init__(self, timeout: float = 300.0, tol: float = 1e-6) -> None:

        self.timeout = timeout  # total budget for one image 
        self.tol = tol # a margin must be below -tol 


    @staticmethod
    def _affine_layers(model: nn.Module, base: torch.Tensor, free: torch.Tensor):

        """Split `model` at its ReLUs into affine maps z_k = W_k a_{k-1} + b_k.
        a_{-1} is the vector of free (patch) pixels; all other pixels stay fixed at `base`.
        Assumes the layers run in the order given by model.modules()
        Returns a list of (W, b) numpy arrays, float64."""
        
        leaves = [m for m in model.modules() if not list(m.children())]
        
        segs, cur = [], []
        for m in leaves:
            if isinstance(m, nn.ReLU):
                segs.append(nn.Sequential(*cur))
                cur = []
            else:
                cur.append(m)
        segs.append(nn.Sequential(*cur))

        flat = base.flatten()

        def embed(xf):
            v = flat.clone()
            v[free] = xf
            return v.view_as(base)

        jac = torch.autograd.functional.jacobian
        xf0 = flat[free].clone()

        # first segment: free pixels -> first pre-activation
        f = lambda xf: segs[0](embed(xf)).flatten()
        W = jac(f, xf0, vectorize=True)
        b = f(torch.zeros_like(xf0))
        layers = [(W.detach().numpy(), b.detach().numpy())]
        out = segs[0](base)
        shape, a = out.shape, torch.relu(out.flatten()).detach()

        # later segments: post-ReLU vector -> next pre-activation
        for seg in segs[1:]:
            g = lambda v, seg=seg, shape=shape: seg(v.view(shape)).flatten()

            W = jac(g, a, vectorize=True)

            b = g(torch.zeros_like(a))

            layers.append((W.detach().numpy(), b.detach().numpy()))
            out = seg(a.view(shape))
            shape, a = out.shape, torch.relu(out.flatten()).detach()
            
        return layers

    @staticmethod
    def _check_counterexample(model, dev, lb, ub, free, xf, target):
        """Rebuild the full image from the solver's patch values and test it on the REAL
        float32 model. Returns the image (C, H, W) if it is misclassified, else None."""
        lbf = lb.flatten().to(dev).float()
        ubf = ub.flatten().to(dev).float()
        x = ((lbf + ubf) / 2).clone()
        x[free.to(dev)] = torch.as_tensor(xf, dtype=torch.float32, device=dev)
        x = torch.minimum(torch.maximum(x, lbf), ubf)            # solver tolerance may leave the box
        x = x.view_as(lb)
        with torch.no_grad():
            pred = int(model(x).argmax(dim=1))
        return x.squeeze(0).cpu() if pred != target else None

    
    def verify(self, model: nn.Module, spec: PatchSpec, target: int) -> VerificationResult:
        import scipy.sparse as sp
        from scipy.optimize import Bounds, LinearConstraint, milp

        t0 = time.monotonic()
        lb, ub = spec.lb, spec.ub
        if lb.ndim == 3:
            lb, ub = lb.unsqueeze(0), ub.unsqueeze(0)
        dev = next(model.parameters()).device
        dm = copy.deepcopy(model).double().eval().cpu()          # float64 copy for the encoding
        lb64, ub64 = lb.detach().double().cpu(), ub.detach().double().cpu()
        base = (lb64 + ub64) / 2
        free = (ub64 > lb64).flatten().nonzero().flatten()
        n = int(free.numel())

        # nothing to perturb: just evaluate the model
        if n == 0:
            with torch.no_grad():
                pred = int(dm(base).argmax(dim=1))
            return VerificationResult("verified" if pred == target else "violated", {"free_pixels": 0})

        # affine layers over the free pixels (+ safety check against the real model)

        layers = self._affine_layers(dm, base, free)
        a = base.flatten()[free].numpy()
        for k, (W, b) in enumerate(layers):
            z = W @ a + b
            a = np.maximum(z, 0) if k < len(layers) - 1 else z
        with torch.no_grad():
            ref = dm(base).flatten().numpy()
        if not np.allclose(a, ref, atol=1e-7):
            raise RuntimeError("Affine reconstruction does not match the model; "
                               "the layer-order assumption of _affine_layers is violated.")

        # interval bounds on every pre-activation
        x_lo = lb64.flatten()[free].numpy()
        x_hi = ub64.flatten()[free].numpy()
        lo, hi = x_lo, x_hi
        pre = []                                                 # [(zl, zu)] per ReLU layer
        for W, b in layers[:-1]:
            Wp, Wn = np.maximum(W, 0), np.minimum(W, 0)
            zl = Wp @ lo + Wn @ hi + b
            zu = Wp @ hi + Wn @ lo + b
            pre.append((zl, zu))
            lo, hi = np.maximum(zl, 0), np.maximum(zu, 0)

        WL, bL = layers[-1]
        K = WL.shape[0]
        D = WL - WL[target]                                      # row k: y_k - y_target = D[k] @ a_last + off[k]
        off = bL - bL[target]
        marg_ub = np.maximum(D, 0) @ hi + np.minimum(D, 0) @ lo + off
        cand = [k for k in range(K) if k != target and marg_ub[k] >= 0]   # others already proved by IBP
        cand.sort(key=lambda k: -marg_ub[k])
        n_unstable = [int(((zl < 0) & (zu > 0)).sum()) for zl, zu in pre]
        info = {"free_pixels": n, "unstable_per_layer": n_unstable, "classes_pruned_by_ibp": K - 1 - len(cand)}
        if not cand:
            return VerificationResult("verified", {**info, "by": "interval bounds"})

        #variable layout [x | z_1 a_1 d_1 | z_2 a_2 d_2 | ...]
        nvar = n
        z_off, a_off, d_col = [], [], []
        for zl, zu in pre:
            m = len(zl)
            z_off.append(nvar); nvar += m
            a_off.append(nvar); nvar += m
            unst = (zl < 0) & (zu > 0)
            dc = np.full(m, -1)
            dc[unst] = nvar + np.arange(int(unst.sum()))
            nvar += int(unst.sum())
            d_col.append(dc)

        vlb, vub = np.zeros(nvar), np.zeros(nvar)
        integ = np.zeros(nvar)
        vlb[:n], vub[:n] = x_lo, x_hi
        for k, (zl, zu) in enumerate(pre):
            m = len(zl)
            zs, as_ = slice(z_off[k], z_off[k] + m), slice(a_off[k], a_off[k] + m)
            vlb[zs], vub[zs] = zl, zu
            vlb[as_], vub[as_] = np.maximum(zl, 0), np.maximum(zu, 0)
            dcols = d_col[k][d_col[k] >= 0]
            vub[dcols] = 1.0
            integ[dcols] = 1

        def sel(nrows, cols, vals):
            r = np.tile(np.arange(nrows), len(cols))
            return sp.csr_matrix((np.concatenate(vals), (r, np.concatenate(cols))), shape=(nrows, nvar))

        A, clo, chi = [], [], []
        prev_off, prev_dim = 0, n
        for k, (W, b) in enumerate(layers[:-1]):
            zl, zu = pre[k]
            m = len(zl)
            zc = z_off[k] + np.arange(m)
            ac = a_off[k] + np.arange(m)
            # affine part:  z_k - W_k a_{k-1} = b_k
            parts = []
            if prev_off > 0:
                parts.append(sp.csr_matrix((m, prev_off)))
            parts.append(-sp.csr_matrix(W))
            if nvar - prev_off - prev_dim > 0:
                parts.append(sp.csr_matrix((m, nvar - prev_off - prev_dim)))
            A.append(sel(m, [zc], [np.ones(m)]) + sp.hstack(parts, format="csr"))
            clo.append(b); chi.append(b)
            # always-active neurons: a = z
            act = np.where(zl >= 0)[0]
            if len(act):
                o = np.ones(len(act))
                A.append(sel(len(act), [ac[act], zc[act]], [o, -o]))
                clo.append(np.zeros(len(act))); chi.append(np.zeros(len(act)))
            # unstable neurons: big-M encoding with binary d
            un = np.where((zl < 0) & (zu > 0))[0]
            if len(un):
                l, u, s = zl[un], zu[un], len(un)
                o, dcn = np.ones(len(un)), d_col[k][un]
                A.append(sel(s, [ac[un], zc[un]], [o, -o]))                 # a >= z
                clo.append(np.zeros(s)); chi.append(np.full(s, np.inf))
                A.append(sel(s, [ac[un], zc[un], dcn], [o, -o, -l]))        # a <= z - l(1-d)
                clo.append(np.full(s, -np.inf)); chi.append(-l)
                A.append(sel(s, [ac[un], dcn], [o, -u]))                    # a <= u d
                clo.append(np.full(s, -np.inf)); chi.append(np.zeros(s))
            prev_off, prev_dim = a_off[k], m

        if A:
            cons = LinearConstraint(sp.vstack(A, format="csr"), np.concatenate(clo), np.concatenate(chi)) # type: ignore
        else:
            cons = ()
        if pre:
            last_off, last_dim = a_off[-1], len(pre[-1][0])
        else:
            last_off, last_dim = 0, n                            # network without ReLUs
        bounds = Bounds(vlb, vub) # type: ignore

        #  one MILP per candidate class:  max y_k - y_target
        unknown = False
        solved = 0
        for k in cand:
            remaining = self.timeout - (time.monotonic() - t0)
            if remaining <= 0:
                unknown = True
                break
            c = np.zeros(nvar)
            c[last_off:last_off + last_dim] = -D[k]              # milp minimizes
            res = milp(c, constraints=cons, integrality=integ, bounds=bounds,
                       options={"time_limit": remaining, "disp": False})
            solved += 1

            if res.x is not None:                                # any feasible point: try it as counterexample
                cex = self._check_counterexample(model, dev, lb, ub, free, res.x[:n], target)
                if cex is not None:
                    return VerificationResult("violated", {**info, "counterexample": cex, "class": k})

            if res.status == 0 and res.x is not None:            # solved to optimality
                if -res.fun + off[k] < -self.tol:
                    continue                                     # class k can never beat target
                unknown = True                                   # margin >= 0 but no confirmed counterexample
            elif res.status == 1:                                # time limit: use the dual bound if there is one
                dual = getattr(res, "mip_dual_bound", None)
                if dual is not None and np.isfinite(dual) and (-dual + off[k]) < -self.tol:
                    continue
                unknown = True
            else:
                unknown = True

        info["classes_solved"] = solved
        info["elapsed"] = time.monotonic() - t0
        return VerificationResult("unknown" if unknown else "verified", info)
        
        


_BACKENDS: dict[str, Callable[[], VerificationBackend]] = {
    "lirpa": LiRPABackend,
    "abcrown": AlphaBetaCROWN2Backend,
    "milp": MILPBackend,
}


def register_backend(name: str, factory: Callable[[], VerificationBackend]) -> None:
    """Register here a new user-defined verification algorithm"""
    _BACKENDS[name] = factory


# this allows distinguishing between two lirpa backend with different kwargs.
def _freeze_kwargs(kwargs: dict) -> str:
  """Converts kwargs into a deterministic, hashable key"""
  return json.dumps(kwargs, sort_keys=True, default=str)


class Verifier:
    def __init__(self, model: nn.Module, device: str | torch.device = "cpu") -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self._instances: dict[tuple[str, str], VerificationBackend] = {}

    def _get_backend(self, algorithm: str, **kwargs) -> VerificationBackend:
        if algorithm not in _BACKENDS:
            raise ValueError(f"Unknown algorithm {algorithm!r}. Available: {list(_BACKENDS)}")
        cache_key = (algorithm, _freeze_kwargs(kwargs))
        if cache_key not in self._instances:
            self._instances[cache_key] = _BACKENDS[algorithm](**kwargs)
        # if algorithm not in self._instances:
        #     self._instances[algorithm] = _BACKENDS[algorithm](**kwargs)
        return self._instances[cache_key]

    def verify( 
        self,
        image: torch.Tensor,
        target:int,
        top_left: Coord,
        patch_size: Size,
        epsilon: float = 1.0,
        algorithm: AlgorithmName | str = "lirpa",
        **kwargs
    ) -> VerificationResult:
        spec = PatchSpec.from_patch(
            image=image.to(self.device),
            top_left=top_left,
            patch_size=patch_size,
            epsilon=epsilon,
        )
        return self._get_backend(algorithm, **kwargs).verify(self.model, spec, target)



def verify(
    model: nn.Module,
    image: torch.Tensor,
    target: int,
    top_left: Coord,
    patch_size: Size,
    epsilon: float = 1.0,
    algorithm: AlgorithmName | str = "lirpa",
    device: str | torch.device = "cpu"
) -> VerificationResult:
    """Convenience function matching the stateless call signature."""
    return Verifier(model=model, device=device).verify(
        image=image, target=target, top_left=top_left,
        patch_size=patch_size, epsilon=epsilon, algorithm=algorithm,
    )

