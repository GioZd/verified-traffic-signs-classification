import glob
from itertools import product
import os
import time

import matplotlib.pyplot as plt

import torch
from torchvision.transforms import v2

from cnn_tools import (
    ImageDataset,
    ImgAnnotations,
    get_labels_from_annotations,
    CNN
)
from verification_tools import (
    PatchSpec,
    RandomSearchAttack,
    PGDAttack,
    margin
)
from timer_decorator import timer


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


@timer
def test_random_attack():
    csv_paths = glob.glob(
        os.path.join('data', 'Testing', '*', '*.csv')
    )
    ppm_paths = glob.glob(
        os.path.join('data', 'Testing', '*', '*.ppm')
    )
    img_annotations = ImgAnnotations(*csv_paths, delimiter=';')
    labels = get_labels_from_annotations(
        ppm_paths, img_annotations, agg_rule=categorize_signs
    )
    crop_transformation = v2.Compose([
        v2.ToImage(),
        v2.Resize((64, 64), antialias=True, interpolation='bilinear'),
        v2.ToDtype(torch.float32, scale=True)
    ])
    dataset = ImageDataset(ppm_paths, labels, transform=crop_transformation)

    x, _ = dataset[0]
    print(x.shape)
    PATH = os.path.join('weights', 'belgium_tsc_64x64_basic.pt')
    model = CNN(num_classes=5)
    model.load_state_dict(torch.load(PATH, weights_only=True, map_location='cpu'))
    model.eval()
    logits: torch.Tensor = model(x.unsqueeze(0))
    target = logits.argmax(dim=1)
    attacker = RandomSearchAttack()
    patchspec = PatchSpec.from_patch(x, (16,16), patch_size=(10,10))
    attack_result = attacker(model, spec=patchspec, target=int(target))
    print(attack_result)
    return attack_result


@timer
def test_pgd_attack():
    csv_paths = glob.glob(
        os.path.join('data', 'Testing', '*', '*.csv')
    )
    ppm_paths = glob.glob(
        os.path.join('data', 'Testing', '*', '*.ppm')
    )
    img_annotations = ImgAnnotations(*csv_paths, delimiter=';')
    labels = get_labels_from_annotations(
        ppm_paths, img_annotations, agg_rule=categorize_signs
    )
    crop_transformation = v2.Compose([
        v2.ToImage(),
        v2.Resize((64, 64), antialias=True, interpolation='bilinear'),
        v2.ToDtype(torch.float32, scale=True)
    ])
    dataset = ImageDataset(ppm_paths, labels, transform=crop_transformation)

    x, _ = dataset[0]
    print(x.shape)
    PATH = os.path.join('weights', 'belgium_tsc_64x64_augmented.pt')
    model = CNN(num_classes=5)
    model.load_state_dict(torch.load(PATH, weights_only=True, map_location='cpu'))
    model.eval()
    logits: torch.Tensor = model(x.unsqueeze(0))
    target = logits.argmax(dim=1)

    patchspec = PatchSpec.from_patch(x, (40,20), patch_size=(16,16))

    weak_attacker = PGDAttack(steps=4, restarts=3, rel_step=0.5)
    weak_attack_result = weak_attacker(model, spec=patchspec, target=int(target))

    strong_attacker = PGDAttack(steps=40, restarts=60, rel_step=0.1)
    strong_attack_result = strong_attacker(model, spec=patchspec, target=int(target))

    print("Weak PGD Attack (4 steps, alpha=0.5, 3 restarts):") 
    print(weak_attack_result)
    print("Stronger PGD Attack (40 steps, alpha=0.1, 60 restarts):") 
    print(strong_attack_result)

    base_margin = margin(logits, int(target)).detach()

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    img = x.detach().cpu()
    img_hwc = img.permute(1, 2, 0).numpy()
    ax[0].imshow(img_hwc)
    ax[0].set_title(f"Margin: {float(base_margin):.3f}")
    if strong_attack_result.adversarial is not None:
        img_corrupted = strong_attack_result.adversarial.detach().cpu()
        img_corrupted_hwc = img_corrupted.permute(1,2,0).cpu().numpy()
        ax[1].imshow(img_corrupted_hwc)
    ax[1].set_title(f"Margin: {strong_attack_result.best_margin:.3f}")

    plt.suptitle("PGD Falsification with 40 steps, alpha=0.1, 60 restarts")
    plt.show()


def test_augmentation():
    csv_paths = glob.glob(
        os.path.join('data', 'Testing', '*', '*.csv')
    )
    ppm_paths = glob.glob(
        os.path.join('data', 'Testing', '*', '*.ppm')
    )
    img_annotations = ImgAnnotations(*csv_paths, delimiter=';')
    labels = get_labels_from_annotations(
        ppm_paths, img_annotations, agg_rule=categorize_signs
    )
    crop_transformation = v2.Compose([
        v2.ToImage(),
        v2.Resize((64, 64), antialias=True, interpolation='bilinear'),
        v2.ToDtype(torch.float32, scale=True),
        v2.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.3, 3.4), value='random'), # type:ignore
        v2.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.3, 3.4), value='random'), # type: ignore
        v2.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.3, 3.4), value='random') # type: ignore
    ])
    dataset = ImageDataset(ppm_paths, labels, transform=crop_transformation)

    fig, ax = plt.subplots(3, 5, figsize=(10, 5))
    for i, j in product(range(3), range(5)):
        x, _ = dataset[0]
        img = x.detach().cpu()
        img_hwc = img.permute(1, 2, 0).numpy()
        ax[i, j].imshow(img_hwc)
        ax[i, j].axis('off')
    plt.suptitle("Random Patch Occlusion for Robust Training")
    plt.show()

if __name__ == '__main__':
    test_random_attack()
    test_pgd_attack()
    test_augmentation()