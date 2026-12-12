import argparse 
import copy
import itertools 
import os 

import torch
import tqdm
from torch import nn
from torchvision.transforms import v2

from cnn_tools import CNN  
from verification_tools import (
    PGDAttack, 
    Verifier,
    register_backend,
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
    parser.add_argument("--milp-timeout", type=float, default=1.0, help="Seconds per patch for MILP.")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N test images (trial run).")
   
    return parser.parse_args()


def replace_dropout_with_identity(module: nn.Module) -> None:
  for name, child in module.named_children():
    if isinstance(child, nn.Dropout):
      setattr(module, name, nn.Identity())
    else:
      replace_dropout_with_identity(child)


def artverify(verifier: Verifier, 
              x: torch.Tensor, 
              target: int,
              algorithms: list[str],
              patch_size: tuple[int, int] = (4, 4),
              stride: tuple[int, int] = (4, 4),
              top_left_px: tuple[int, int] = (16, 16),
              bottom_right_px: tuple[int, int] = (47, 47),
              epsilon: float = 1.0) -> str:
 
    rows = range(top_left_px[0], bottom_right_px[0] + 1, stride[0])
    cols = range(top_left_px[1], bottom_right_px[1] + 1, stride[1])

    for r, c in itertools.product(rows, cols):
        for algorithm in algorithms:
            status = verifier.verify(
                x, target, (r, c), patch_size, epsilon, algorithm
            ).status
            if status != "unknown":
                break
        if status == "violated":
            return "falsified"
        if status == "unknown":
            return "timeout"
    return "verified"



def compute_verification(model_name: str,
                         algorithms: list[str],
                         patch_size: tuple[int, int] = (4, 4),
                         stride: tuple[int, int] = (4, 4),
                         top_left_px: tuple[int, int] = (16, 16),
                         bottom_right_px: tuple[int, int] = (47, 47),
                         device: torch.device | None = None,
                         limit: int | None = None,
                         milp_timeout: float = 10.0,
                         **kwargs) -> dict[str, float]:

    
    my_device = device or get_default_device()
    model = CNN(num_classes=5)
    model.load_state_dict(torch.load(os.path.join('weights', f"{model_name}.pt"),
                                     weights_only=True, map_location='cpu'))
    vmodel = copy.deepcopy(model)
    replace_dropout_with_identity(vmodel)
    vmodel.eval()
    vmodel.to(my_device)
    testset = get_dataset('Testing', agg_rule=categorize_signs)

    register_backend("lirpa", lambda: LiRPABackend())
    register_backend("milp", lambda: MILPBackend(timeout=milp_timeout))
    verifier = Verifier(vmodel, device=my_device)
    attacker = PGDAttack(**kwargs)
    grid = dict(patch_size=patch_size, stride=stride,
                top_left_px=top_left_px, bottom_right_px=bottom_right_px)

    outcomes = {'correct': 0, 'falsified': 0, 'verified': 0, 'timeout': 0}
    total_samples = min(len(testset), limit) if limit else len(testset)
    for i in tqdm.trange(total_samples, leave=True, dynamic_ncols=True):
        x, label = testset[i]
        x = x.to(my_device)
        target = int(label)
        if vmodel(x.unsqueeze(0)).argmax(dim=1).item() != target:
            continue  # skip when the model is already misclassified
        outcomes['correct'] += 1

        if artattack(vmodel, x, target, attacker, **grid).success:
            outcomes['falsified'] += 1
        else:
            outcomes[artverify(verifier, x, target, algorithms, **grid)] += 1

    return {
        'accuracy': outcomes['correct'] / total_samples,
        'falsification_rate': outcomes['falsified'] / total_samples,
        'verification_rate': outcomes['verified'] / total_samples,
        'timeout_rate': outcomes['timeout'] / total_samples,
        'n_samples': total_samples }


def outer_verification_loop(device: torch.device, algorithms: list[str],
                            limit: int | None, milp_timeout: float):
    for name in ['belgium_tsc_64x64_basic',
                 'belgium_tsc_64x64_augmented',
                 'belgium_tsc_64x64_adversarial']:
        print("===========================")
        print(f"Verifying model {name} with {algorithms}...")
        perf = compute_verification(model_name=name,
                                    algorithms=algorithms,
                                    patch_size=(4, 4),
                                    stride=(4, 4),
                                    top_left_px=(16, 16),
                                    bottom_right_px=(47, 47),
                                    device=device,
                                    limit=limit,
                                    milp_timeout=milp_timeout,
                                    steps=5, restarts=6, rel_step=0.2)

        print(f"Total number of samples: {perf['n_samples']}")
        print(f"Clean Accuracy:     {perf['accuracy']:.1%}")
        print(f"Falsification Rate: {perf['falsification_rate']:.1%}")
        print(f"Verification Rate:  {perf['verification_rate']:.1%}")
        print(f"Timeout Rate:       {perf['timeout_rate']:.1%}")


if __name__ == '__main__':
    args = parse_arguments()
    DEVICE = torch.device(args.device) if args.device else get_default_device()
    outer_verification_loop(DEVICE, args.algorithms, args.limit, args.milp_timeout)