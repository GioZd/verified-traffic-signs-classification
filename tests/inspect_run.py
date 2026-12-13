import json
import glob
import itertools
from typing import Any, Literal
import os

import torch
import torch.nn as nn
from torchvision.transforms import v2
import tqdm

from verification_tools import (
    PatchSpec,
    PatchAttack,
    PGDAttack,
    RandomSearchAttack
)
from cnn_tools import (
    CNN,
    get_labels_from_annotations, 
    ImgAnnotations,
    ImageDataset
)

def get_default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def categorize_signs(lab) -> int:
    """For the BelgiumTSC dataset, this function aggregates:
    - 0-16 -> 0: danger signs.
    - 17-21, 44, 60-61 -> 1: yield signs (stop, yield and others).
    - 22-32, 40-43 -> 2: prohibitions.
    - 33-39 -> 3: obligations.
    - 45-59 -> 4: indications.
    - -1 for anything else.
    """
    lab = int(lab)
    if lab in {0, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16}:
        return 0
    elif lab in {17,18,19,20,21,44,60,61}:
        return 1
    elif lab in {22,23,24,25,26,27,28,29,30,31,32,40,41,42,43}:
        return 2
    elif lab in {33,34,35,36,37,38,39}:
        return 3
    elif lab in {45,46,47,48,49,50,51,52,53,54,55,56,57,58,59}:
        return 4
    else:
        return -1


def get_dataset(which: Literal['Training', 'Testing'] = 'Training', **kwargs) -> ImageDataset:
    csv_paths = sorted(glob.glob(
        os.path.join('data', which, '*', '*.csv')
    ))
    ppm_paths = sorted(glob.glob(
        os.path.join('data', which, '*', '*.ppm')
    ))
    img_annotations = ImgAnnotations(*csv_paths, delimiter=';')
    agg_rule = kwargs.get('agg_rule', lambda x: int(x))
    labels = get_labels_from_annotations(
        ppm_paths, img_annotations, agg_rule=agg_rule
    )
    crop_transformation = kwargs.get(
        'transform', 
        v2.Compose([
            v2.ToImage(),
            v2.Resize((64, 64), antialias=True, interpolation='bilinear'),
            v2.ToDtype(torch.float32, scale=True)
        ])
    )
    dataset = ImageDataset(ppm_paths, labels, transform=crop_transformation)
    return dataset


def artattack(model: nn.Module, 
                  x: torch.Tensor,
                  target: int,
                  attacker: PatchAttack,
                  patch_size: tuple[int, int] = (4, 4), 
                  stride: tuple[int, int] = (4, 4),
                  top_left_px: tuple[int, int] = (16, 16),
                  bottom_right_px: tuple[int, int] = (47, 47)):
    """Performs adversarial attacks over a range of patches for the same image."""
    H, W = x.shape[-2:]
    tly, tlx = top_left_px
    bry, brx = bottom_right_px

    if not (0 <= tly < H and 0 <= tlx < W):
        raise IndexError(
            f"top_left_px must be within"
            f" [(0, 0), ({H - 1}, {W - 1})], got {top_left_px}."
        )
    if not (0 <= bry < H and 0 <= brx < W):
        raise IndexError(
            f"bottom_right_px must be within"
            f" [(0, 0), ({H - 1}, {W - 1})], got {bottom_right_px}."
        )
    if bry < tly or brx < tlx:
        raise ValueError(
            f"bottom_right_px {bottom_right_px} must be >= top_left_px {top_left_px}."
        )
    if stride[0] <= 0 or stride[1] <= 0:
        raise ValueError(f"stride must have positive entries, got {stride}.")

    tly, tlx = top_left_px
    bry, brx = bottom_right_px
    rows = range(tly, bry + 1, stride[0])
    cols = range(tlx, brx + 1, stride[1])
    for r, c in itertools.product(rows, cols):
        spec = PatchSpec.from_patch(x, top_left=(r, c), patch_size=patch_size)
        attack_result = attacker(model, spec, target)
        if attack_result.success:
            return attack_result
    return attack_result


def compute_robustness(model_name: str, 
                       attack: Literal['random', 'pgd'] = 'pgd',
                       patch_size: tuple[int, int] = (4, 4), 
                       stride: tuple[int, int] = (4, 4),
                       top_left_px: tuple[int, int] = (16, 16),
                       bottom_right_px: tuple[int, int] = (47, 47),
                       special_list: list[int] | None = None,
                       device: torch.device | None = None,
                       **kwargs) -> dict[str, Any]:
    """Performs adversarial attacks over a set of images"""
    my_device = device or get_default_device()
    PATH = os.path.join('weights', f"{model_name}.pt")
    model = CNN(num_classes=5)
    model.load_state_dict(torch.load(PATH, weights_only=True, map_location='cpu'))
    model.to(my_device)
    model.eval()
    testset = get_dataset('Testing', agg_rule=categorize_signs)

    if attack=='random':
        attacker = RandomSearchAttack(**kwargs)
    elif attack=='pgd':
        attacker = PGDAttack(**kwargs)
    else:
        raise ValueError(f"{str(attack)} non valid attack name.")

    correct_preds = 0
    correct_adversarial_preds = 0
    falsified_samples = 0
    total_samples = len(testset)
    n_samples = total_samples if special_list is None else len(special_list)
    if special_list is not None:
        pbar = tqdm.trange(len(special_list), leave=True, dynamic_ncols=True)
    else:
        pbar = tqdm.trange(total_samples, leave=True, dynamic_ncols=True)
    for i in pbar:
        x, label = testset[i] if special_list is None else testset[special_list[i]]
        assert label.ndim == 0, "label should be 0-dimensional (a number)"
        x = x.to(my_device)
        target = label.long().to(my_device)
        logits: torch.Tensor = model(x.unsqueeze(0))
        pred = logits.argmax(dim=1)

        is_cleanly_correct = (pred == target).item()
        correct_preds += int(is_cleanly_correct)
        if not is_cleanly_correct:
            continue # skip when the model is already misclassified

        attack_result = artattack(model, x, int(target.item()), attacker,
                                  patch_size=patch_size,
                                  stride=stride,
                                  top_left_px=top_left_px,
                                  bottom_right_px=bottom_right_px)
    
        if attack_result.success and attack_result.adversarial is not None:
            falsified_samples += 1
            # adv_logits: torch.Tensor = model(attack_result.adversarial.unsqueeze(0))
            # adv_pred = adv_logits.argmax(dim=1)
            # correct_adversarial_preds += (adv_pred == target).sum().item()
        else:
            correct_adversarial_preds += 1 # (pred == target).sum().item()
        pbar.set_postfix(ok=correct_preds, fal=falsified_samples, to=correct_preds)

    accuracy = correct_preds/n_samples
    adversarial_accuracy = correct_adversarial_preds/n_samples
    conditioned_adversarial_accuracy = (
        adversarial_accuracy/accuracy if accuracy > 0 else float('nan')
    )
    falsification_rate = falsified_samples/n_samples

    return {
        'attack_type': attack,
        'accuracy': accuracy,
        'adversarial_accuracy': adversarial_accuracy,
        'conditioned_adversarial_accuracy': conditioned_adversarial_accuracy,
        'falsification_rate': falsification_rate,
        'n_samples': n_samples
    } | kwargs


if __name__ == '__main__':
    with open(os.path.join('logs', 'verification-run-2026-12-12_21-03-35.json')) as f:
        d = json.load(f)
    d1 = d['belgium_tsc_64x64_augmented']
    d2 = d['belgium_tsc_64x64_adversarial']
    print("Unknown verification status of 'belgium_tsc_64x64_augmented:'")
    # print(len(d1['id']))
    # correct_ids1 = list(filter(lambda x: d1['predicted_label'][x]==d1['true_label'][x], d1['id']))
    special_ids = {}
    special_ids['belgium_tsc_64x64_augmented'] = [id for i, id in enumerate(d1['id']) if d1['i_timeout'][i]]
    print(special_ids['belgium_tsc_64x64_augmented'])

    print("Unknown verification status of 'belgium_tsc_64x64_adversarial:'")
    # print(len(d1['id']))
    # correct_ids1 = list(filter(lambda x: d1['predicted_label'][x]==d1['true_label'][x], d1['id']))
    special_ids['belgium_tsc_64x64_adversarial'] = [id for i, id in enumerate(d2['id']) if d2['i_timeout'][i]]
    print(special_ids['belgium_tsc_64x64_adversarial'])

    for name in [# 'belgium_tsc_64x64_basic', 
                 'belgium_tsc_64x64_augmented', 
                 'belgium_tsc_64x64_adversarial']:
        print("===========================")
        print(f"Measuring robustness of model {name}...")
        model_perf = compute_robustness(model_name=name,
                                        attack='pgd',
                                        special_list=special_ids[name],
                                        patch_size=(4,4),
                                        stride=(4,4),
                                        top_left_px=(16,16),
                                        bottom_right_px=(47,47),
                                        device=None,
                                        steps=100, restarts=24, rel_step=0.01)

        print(f"Total number of samples attacked: {model_perf['n_samples']}")
        print(f"Standard Accuracy: {model_perf['accuracy']:.1%}")
        attacker_args = {
            k: v for k,v in model_perf.items() if k not in {
                'accuracy', 'adversarial_accuracy', 
                'conditioned_adversarial_accuracy',
                'falsification_rate', 'n_samples'
            }
        }
        print(f"Adversarial attack with parameters"
              f" {attacker_args}")
        print(f"Adversarial Accuracy: {model_perf['adversarial_accuracy']:.1%}"
              f" ({model_perf['conditioned_adversarial_accuracy']:.1%}" 
              f" of Standard Accuracy)")
        print(f"Falsification Rate: {model_perf['falsification_rate']:.1%}"
              f" (rate of samples that turned a right prediction into a wrong one)")