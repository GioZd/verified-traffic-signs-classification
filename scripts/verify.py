import argparse 
import contextlib
import copy
import datetime as dt
import io
import itertools 
import logging
import json
import os 
import sys
import time
from collections.abc import Callable
from typing import Any, Literal

import torch
import tqdm
from torch import nn
from torchvision.transforms import v2

from cnn_tools import CNN  
from verification_tools import (
    PatchSpec,
    PGDAttack, 
    Verifier,
    VerificationResult,
    register_backend,
    AlphaBetaCROWN2Backend,
    LiRPABackend,
    MILPBackend
)

from falsify import artattack, categorize_signs, get_dataset, get_default_device


"""
Formally verify the model against path perturbations using same patch grid as falsify.py

For every test image the model: 
 falsified: an attack or (a verifier) finds a patch that changes the prediction; 
 verified: proved 
 timeout: neither 

Rates are over the test samples. 
"""

def parse_arguments():
    """Enriches the script with verification options."""
    parser = argparse.ArgumentParser(description="Verify the models on the test set.")
    parser.add_argument("--device", type=str, default=None,
                        help="Target device (e.g., 'cpu', 'cuda'). Auto-detected if omitted.")
    parser.add_argument("--algorithms", type=str, nargs="+", default=["lirpa"],
                        choices=["lirpa", "milp", "abcrown"],
                        help="Verifiers, tried in this order until one decides a patch.")
    parser.add_argument("--timeout", type=float, default=2.0, help="Seconds per patch for MILP/abCROWN.")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N test images (trial run).")
    parser.add_argument("--special", action='store_true', default=False,
                        help="Use --special flag to work only on selected subsets.")
    return parser.parse_args()

@contextlib.contextmanager
def silence_all_output(log_level: int = logging.ERROR):
    """Silence Python stdout/stderr, Python logging, and OS fd 1/2 output."""
    prev_level = logging.root.manager.disable
    logging.disable(log_level)

    # Flush Python buffers before touching file descriptors
    sys.stdout.flush()
    sys.stderr.flush()

    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)

    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        with (
            open(os.devnull, "w", encoding="utf-8") as f_out,
            open(os.devnull, "w", encoding="utf-8") as f_err,
            contextlib.redirect_stdout(f_out),
            contextlib.redirect_stderr(f_err),
        ):
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_stdout_fd, 1)
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stdout_fd)
        os.close(saved_stderr_fd)
        os.close(devnull_fd)
        logging.disable(prev_level)


def replace_dropout_with_identity(module: nn.Module) -> None:
  for name, child in module.named_children():
    if isinstance(child, nn.Dropout):
      setattr(module, name, nn.Identity())
    else:
      replace_dropout_with_identity(child)

def return_elapsed(func):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        t1 = time.perf_counter()
        return result, t1-t0
    return wrapper

@return_elapsed
def artverify(verifier: Verifier, 
              x: torch.Tensor, 
              target: int,
              algorithms: list[str],
              patch_size: tuple[int, int] = (4, 4),
              # stride: tuple[int, int] = (4, 4),
              top_left_px: tuple[int, int] = (16, 16),
              bottom_right_px: tuple[int, int] = (47, 47),
              epsilon: float = 1.0) -> str:

    ph, pw = patch_size

    weak_attacker = PGDAttack(steps=1, restarts=6, rel_step=1.0)
    strong_attacker = PGDAttack(steps=6, restarts=12, rel_step=0.2)
    
    coarse_rows = range(top_left_px[0], bottom_right_px[0] + 1, 2*ph)
    coarse_cols = range(top_left_px[1], bottom_right_px[1] + 1, 2*pw)
    final_status = "verified"
    for r, c in itertools.product(coarse_rows, coarse_cols): 
        coarse_status = verifier.verify(
            x, target,
            (r, c), (2*ph, 2*pw),
            algorithm='lirpa',
            method='CROWN-IBP'
        ).status
        if coarse_status != "verified":
            sub_patches = [
                (r, c),
                (r, c + pw),
                (r + ph, c),
                (r + ph, c + pw),
            ]
            for inner_r, inner_c in sub_patches:
                crown_status = verifier.verify(
                    x, target,
                    (inner_r, inner_c), patch_size,
                    algorithm='lirpa',
                    method='CROWN'
                ).status
                acrown_status = "unknown" # dummy assignment
                if crown_status == "unknown":
                    spec = PatchSpec.from_patch(x, top_left=(inner_r, inner_c), 
                                                patch_size=patch_size, epsilon=epsilon)
                    weak_attack = weak_attacker(verifier.model, spec, target)  
                    if weak_attack.success:
                        return "falsified"
                    strong_attack = strong_attacker(verifier.model, spec, target)
                    if strong_attack.success:
                        return "falsified"

                    acrown_status = verifier.verify(
                        x, target,
                        (inner_r, inner_c), patch_size,
                        algorithm='lirpa',
                        method='alpha-CROWN',
                        iterations = 5,
                        lr_alpha = 0.2
                    ).status

                if crown_status == "unknown" and acrown_status != "verified" and "abcrown" in algorithms:
                    abcrown_result = verifier.verify(
                        x, target,
                        (inner_r, inner_c), patch_size,
                        algorithm='abcrown'
                    )
                    print(abcrown_result.details)
                    abcrown_status = abcrown_result.status
                    if abcrown_status == 'violated':
                        return "falsified"
                    if abcrown_status == 'unknown':
                        final_status = "timeout"

    return final_status
                        

def compute_verification(model_name: str,
                         algorithms: list[str],
                         patch_size: tuple[int, int] = (8, 8),
                         # stride: tuple[int, int] = (8, 8),
                         top_left_px: tuple[int, int] = (16, 16),
                         bottom_right_px: tuple[int, int] = (47, 47),
                         device: torch.device | None = None,
                         limit: int | None = None,
                         timeout: float = 1.5,
                         special: Literal['adversarial', 'augmented'] | None = None,
                         **kwargs) -> dict[str, Any]:

    
    my_device = device or get_default_device()
    model = CNN(num_classes=5)
    model.load_state_dict(torch.load(os.path.join('weights', f"{model_name}.pt"),
                                     weights_only=True, map_location='cpu'))
    vmodel = copy.deepcopy(model)
    replace_dropout_with_identity(vmodel)
    vmodel.eval()
    vmodel.to(my_device)
    testset = get_dataset('Testing', agg_rule=categorize_signs)

    register_backend("lirpa", lambda **kw: LiRPABackend(**kw))
    register_backend("milp", lambda: MILPBackend(timeout=timeout))
    register_backend("abcrown", lambda: AlphaBetaCROWN2Backend(timeout=timeout, 
                                                           abcrown_dir=os.path.join(
                                                               'alpha-beta-CROWN',
                                                               'complete_verifier'
                                                            )))
    verifier = Verifier(vmodel, device=my_device)
    # attacker = PGDAttack(**kwargs)
    # grid = dict(patch_size=patch_size, stride=stride,
    #             top_left_px=top_left_px, bottom_right_px=bottom_right_px)

    outcomes = {'correct': 0, 'falsified': 0, 'verified': 0, 'timeout': 0}
    insights = {
        'id': [], 
        'true_label': [], 
        'predicted_label': [], 
        'i_verified': [],
        'i_falsified': [],
        'i_timeout': [],
        'i_elapsed_time': []
    }
    total_samples = min(len(testset), limit) if limit else len(testset)

    specials = {
        'adversarial': [27, 28, 37, 48, 49, 73, 90, 98, 113, 123, 125, 142, 
                              176, 178, 181, 183, 186, 217, 269, 276, 290, 298, 306, 
                              311, 330, 338, 339, 350, 351, 361, 384, 385, 388],
        'augmented': [25, 29, 36, 39, 44, 47, 48, 51, 113, 122, 123, 145, 165, 167, 
                               179, 181, 185, 216, 222, 224, 226, 257, 263, 279, 287, 348, 374]
    }

    n_samples = total_samples if special is None else (
        min(len(specials[special]), limit) if limit else len(specials[special])
    )
    progressbar = tqdm.trange(n_samples, leave=True, dynamic_ncols=True)
    for i in progressbar:
        idx = i
        if special in specials:
            idx: int = specials[special][i]

        x, label = testset[idx]
        x = x.to(my_device)
        target = int(label)
        with torch.no_grad():
            predicted = int(vmodel(x.unsqueeze(0)).argmax(dim=1).item())

        if predicted != target:
            continue  # skip when the model is already misclassified
        outcomes['correct'] += 1

        with silence_all_output():
            result, elapsed = artverify(
                verifier,
                x,
                target,
                algorithms,
                patch_size,
                top_left_px,
                bottom_right_px,
            )
        # result, elapsed = artverify(verifier, x, target, 
        #                    patch_size, top_left_px, bottom_right_px)
        outcomes[result] += 1

        insights['id'].append(idx)
        insights['true_label'].append(target)
        insights['predicted_label'].append(predicted)
        insights['i_verified'].append(result == 'verified')
        insights['i_falsified'].append(result == 'falsified')
        insights['i_timeout'].append(result == 'timeout')
        insights['i_elapsed_time'].append(elapsed)

        progressbar.set_postfix(
            ok=outcomes["correct"],
            ver=outcomes["verified"],
            fal=outcomes["falsified"],
            to=outcomes["timeout"],
        )
        # sys.stdout.flush()

    return outcomes | {'n_samples': n_samples } | insights


def outer_verification_loop(device: torch.device, algorithms: list[str],
                            limit: int | None, timeout: float, 
                            special: bool = False):
    all_results: dict[str, Any] = {}
    for name in [# 'belgium_tsc_64x64_basic',
                 'belgium_tsc_64x64_augmented',
                 'belgium_tsc_64x64_adversarial']:
        special_arg = None if special == False else (
            'adversarial' if 'adversarial' in name
            else ('augmented' if 'augmented' in name else None)
        )
        print("===========================")
        print(f"Verifying model {name} with {algorithms}...")
        perf = compute_verification(model_name=name,
                                    algorithms=algorithms,
                                    patch_size=(4, 4),
                                    top_left_px=(16, 16),
                                    bottom_right_px=(47, 47),
                                    device=device,
                                    limit=limit,
                                    timeout=timeout,
                                    special=special_arg)

        n = perf['n_samples']
        print(f"Total number of samples: {perf['n_samples']}")
        print(f"Correct:        {perf['correct']} ({perf['correct']/n:.1%})")
        print(f"Falsified:      {perf['falsified']} ({perf['falsified']/n:.1%})")
        print(f"Verificated:    {perf['verified']} ({perf['verified']/n:.1%})")
        print(f"Timeout:        {perf['timeout']} ({perf['timeout']/n:.1%})")

        all_results[name] = perf

    timestamp = timestamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs('logs', exist_ok=True)
    with open(os.path.join('logs', f"verification-run-{timestamp}.json"), 'w') as f:
        json.dump(all_results, f, indent=2)


if __name__ == '__main__':
    args = parse_arguments()
    DEVICE = torch.device(args.device) if args.device else get_default_device()
    special: bool = args.special
    with open(os.path.join('logs', 'verification-run-2026-12-12_21-03-35.json')) as f:
        d = json.load(f)
    d1 = d['belgium_tsc_64x64_augmented']
    d2 = d['belgium_tsc_64x64_adversarial']
    special_ids = {}

    if special:
        print("Unknown verification status of 'belgium_tsc_64x64_augmented:'")
        special_ids['belgium_tsc_64x64_augmented'] = [id for i, id in enumerate(d1['id']) if d1['i_timeout'][i]]
        print(special_ids['belgium_tsc_64x64_augmented'])

        print("Unknown verification status of 'belgium_tsc_64x64_adversarial:'")
        special_ids['belgium_tsc_64x64_adversarial'] = [id for i, id in enumerate(d2['id']) if d2['i_timeout'][i]]
        print(special_ids['belgium_tsc_64x64_adversarial'])

    outer_verification_loop(DEVICE, args.algorithms, args.limit, args.timeout, special)