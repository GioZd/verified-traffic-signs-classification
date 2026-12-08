# built-in modules
import argparse
import datetime as dt
import glob
import os
import pickle
from typing import Literal, Callable, TypeAlias

# external modules
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from torchvision.transforms import v2

import tqdm

# custom modules
from cnn_tools import (
    ImageDataset,
    ImgAnnotations,
    get_labels_from_annotations,
    CNN
)
from verification_tools import PatchSpec

LossFn: TypeAlias = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

def parse_arguments():
    """Enriches the script with training options."""
    parser = argparse.ArgumentParser(description="Hyperparameters for training a CNN.")
    parser.add_argument("-e", "--epochs", type=int, help="Number of epochs.", default=20)
    parser.add_argument("-b", "--batch", type=int, help="Batch size", default=32)
    parser.add_argument("--lr", type=float, help="Learning rate", default=1e-3)
    parser.add_argument("-r", "--robustness", type=int, 
                        help="0 -> no robust training (default)"
                             "1+ -> increasingly more robust training",
                        default=0)
    parser.add_argument(
            "--device",
            type=str,
            default=None,
            help="Target device (e.g., 'cpu', 'cuda', 'mps'). Auto-detected if omitted."
        )
    return parser.parse_args()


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
    csv_paths = glob.glob(
        os.path.join('data', which, '*', '*.csv')
    )
    ppm_paths = glob.glob(
        os.path.join('data', which, '*', '*.ppm')
    )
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


@torch.no_grad()
def test_model(model: nn.Module,
               testloader: DataLoader,
               criterion: LossFn,
               device: torch.device | None = None) -> tuple[float, float]:
    model.eval()
    assert not model.training, "Expected model to be in eval() mode before verification"

    total_loss = 0.0
    total_samples = 0
    correct_preds = 0

    for x, lab in testloader:
        if device is not None:
            x = x.to(device)
            lab = lab.to(device)

        targets = lab.long()
        batch_size = x.size(0)

        output = model(x)
        loss = criterion(output, targets)
        pred = torch.argmax(output, dim=1)

        correct_preds += (pred == targets).sum().item()
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("testloader contains 0 samples.")

    avg_loss = total_loss / total_samples
    accuracy = (correct_preds / total_samples) * 100.0

    print(f"Average test loss: {avg_loss:.3f}")
    print(f"Test accuracy: {accuracy:.1f}%")
    return avg_loss, accuracy


def train_loop(model: nn.Module, 
               trainloader: DataLoader, 
               optimizer: optim.Optimizer,
               criterion: LossFn = nn.CrossEntropyLoss(),
               device: torch.device = torch.device('cpu'),
               testloader: DataLoader | None = None,
               check_test_error_every: int = 1,
               epochs: int = 20,
               **kwargs):

    save_history = kwargs.get('save_history', False)
    history = {}
    if save_history:
        history['train_loss'] = []
        history['train_accuracy'] = []
        history['test_loss'] = []
        history['test_accuracy'] = []

    model.to(device)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_samples = 0
        correct_preds = 0
        loop = tqdm.tqdm(trainloader, 
                         desc=f"Epoch [{epoch+1}/{epochs}]", 
                         leave=True, 
                         dynamic_ncols=True)
        for x, lab in loop:
            x = x.to(device)
            targets = lab.long().to(device)
            batch_size = x.size(0)  

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()

            pred = torch.argmax(output, dim=1)
            correct_preds += (pred == targets).sum().item()
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            loop.set_postfix({
                "Loss": f"{loss.item():.4f}"
            })

        avg_loss = total_loss / total_samples
        accuracy = (correct_preds / total_samples) * 100.0
        if save_history:
            history['train_loss'].append(avg_loss)
            history['train_accuracy'].append(accuracy) 

        if testloader and (epoch+1) % check_test_error_every == 0:
            test_loss, test_acc = test_model(model, testloader, criterion, device=device)
            if save_history:
                padding = [None]*(check_test_error_every-1)
                history['test_loss'].extend(padding + [test_loss])
                history['test_accuracy'].extend(padding + [test_acc])
            model.train()

        # this is to fill the remaining slots of test error
        if save_history and testloader is not None:
            remaining = epochs - len(history["test_loss"])
            history["test_loss"].extend([None] * remaining)
            history["test_accuracy"].extend([None] * remaining)
        
    return model, history


def _no_robust_training(**kwargs):
    """Standard training."""
    epochs: int = kwargs.get('epochs', 20)
    batch_size: int = kwargs.get('batch_size', 32)
    lr: float = kwargs.get('lr', 1e-3)
    save_history: bool = kwargs.get('save_history', False)
    device: torch.device = kwargs.get("device", get_default_device())

    model = CNN(num_classes=5, dropout=0.0)
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"CNN learnable parameters: {num_trainable_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    train_dataset = get_dataset('Training', agg_rule=categorize_signs)
    test_dataset = get_dataset('Testing', agg_rule=categorize_signs)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    _, history = train_loop(model, 
                            train_dataloader, 
                            optimizer, 
                            criterion=nn.CrossEntropyLoss(),
                            epochs=epochs,
                            testloader=test_dataloader,
                            device=device,
                            check_test_error_every=10,
                            save_history = save_history)
    return model, history


def _augmented_training(**kwargs):
    """Training with data augmentation."""
    epochs: int = kwargs.get('epochs', 20)
    batch_size: int = kwargs.get('batch_size', 32)
    lr: float = kwargs.get('lr', 1e-3)
    save_history: bool = kwargs.get('save_history', False)
    device: torch.device = kwargs.get("device", get_default_device())

    model = CNN(num_classes=5, dropout=0.2)
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"CNN learnable parameters: {num_trainable_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    augmented_transform = v2.Compose([
            v2.ToImage(),
            v2.Resize((64, 64), antialias=True, interpolation='bilinear'),
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.3, 3.4), value='random'), # type:ignore
            v2.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.3, 3.4), value='random'), # type: ignore
            v2.RandomErasing(p=0.5, scale=(0.01, 0.1), ratio=(0.3, 3.4), value='random') # type: ignore
    ])
    train_dataset = get_dataset('Training', 
                                agg_rule=categorize_signs, 
                                transform=augmented_transform)
    test_dataset = get_dataset('Testing', agg_rule=categorize_signs)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    _, history = train_loop(model, 
                            train_dataloader, 
                            optimizer, 
                            criterion=nn.CrossEntropyLoss(),
                            epochs=epochs,
                            testloader=test_dataloader,
                            device=device,
                            check_test_error_every=10,
                            save_history = save_history)
    return model, history


def pgd_patch_batch(
    model: nn.Module,
    x: torch.Tensor,
    targets: torch.Tensor,
    patch_size: int = 8,
    steps: int = 5,
    rel_step: float = 0.2,
    restarts: int = 1,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generates adversarial examples for a batch `x` (B, C, H, W) in [0, 1]
    by perturbing a random patch_size x patch_size patch per image.
    """
    was_training = model.training
    model.eval()

    b, c, h, w = x.shape
    device = x.device
    max_top = max(0, h - patch_size)
    max_left = max(0, w - patch_size)

    # Build a binary mask (B, 1, H, W) with 1s inside a random patch_size x patch_size window
    mask = torch.zeros((b, 1, h, w), device=device)
    for i in range(b):
        top = int(
            torch.randint(0, max_top + 1, (1,), 
                          generator=generator, device=device).item()
        ) if max_top > 0 else 0
        left = int(
            torch.randint(0, max_left + 1, (1,), 
                          generator=generator, device=device).item()
        ) if max_left > 0 else 0
        mask[i, :, top : top + patch_size, left : left + patch_size] = 1.0

    # Allowed box [lb, ub] = [0, 1] inside patch, [x, x] outside patch
    lb = torch.where(mask > 0, torch.zeros_like(x), x)
    ub = torch.where(mask > 0, torch.ones_like(x), x)
    spec = PatchSpec(lb=lb, ub=ub)
    box_lb, box_ub = spec.lb, spec.ub
    box_width = box_ub - box_lb

    best_adv = x.detach().clone()
    best_loss = torch.full((b,), float("-inf"), device=device)

    for r in range(restarts):
        if r == 0:
            # Start at box center (matches PGDAttack restart 0 convention)
            adv = ((box_lb + box_ub) / 2.0).detach()
        else:
            u = torch.rand_like(x, generator=generator)
            adv = (box_lb + u * box_width).detach()

        for _ in range(steps):
            adv = adv.detach().requires_grad_(True)
            with torch.enable_grad():
                logits = model(adv)
                per_sample_loss = F.cross_entropy(logits, targets, reduction="none")
                total_loss = per_sample_loss.sum()
                (grad,) = torch.autograd.grad(total_loss, adv)

            step_size = rel_step * box_width
            adv = torch.clamp(adv.detach() + step_size * grad.sign(), 
                              min=box_lb, max=box_ub)

        with torch.no_grad():
            final_loss = F.cross_entropy(model(adv), targets, reduction="none")
            improved = final_loss > best_loss
            best_loss = torch.where(improved, final_loss, best_loss)
            best_adv = torch.where(improved.view(b, 1, 1, 1), adv, best_adv)

    if was_training:
        model.train()

    return best_adv.detach()


def _adversarial_training(**kwargs):
    epochs: int = kwargs.get("epochs", 20)
    batch_size: int = kwargs.get("batch_size", 32)
    lr: float = kwargs.get("lr", 1e-3)
    save_history: bool = kwargs.get("save_history", False)
    device: torch.device = kwargs.get("device", get_default_device())

    model = CNN(num_classes=5, dropout=0.2).to(device)
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"CNN learnable parameters: {num_trainable_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

    train_dataset = get_dataset("Training", agg_rule=categorize_signs)
    test_dataset = get_dataset("Testing", agg_rule=categorize_signs)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    gen = torch.Generator(device=device).manual_seed(0)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": [],
    } if save_history else {}

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0
        correct_preds = 0

        loop = tqdm.tqdm(
            train_dataloader,
            desc=f"Epoch [{epoch + 1}/{epochs}]",
            leave=True,
            dynamic_ncols=True,
        )
        for x, lab in loop:
            x = x.to(device)
            targets = lab.long().to(device)
            bsz = x.size(0)

            # mix some original and some adversarial
            use_pgd = torch.rand(1, generator=gen, device=device).item() < 0.5
            if use_pgd:
                inputs = pgd_patch_batch(
                    model=model,
                    x=x,
                    targets=targets,
                    patch_size=8,
                    steps=5,
                    rel_step=0.2,
                    restarts=1,
                    generator=gen,
                )
            else:
                inputs = x

            optimizer.zero_grad()
            output = model(inputs)
            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()

            pred = torch.argmax(output, dim=1)
            correct_preds += (pred == targets).sum().item()
            total_loss += loss.item() * bsz
            total_samples += bsz
            loop.set_postfix({"Loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / total_samples
        acc = (correct_preds / total_samples) * 100.0
        if save_history:
            history["train_loss"].append(avg_loss)
            history["train_accuracy"].append(acc)

        if test_dataloader and (epoch + 1) % 10 == 0:
            test_loss, test_acc = test_model(model, test_dataloader, criterion, device=device)
            if save_history:
                history["test_loss"].extend([None] * 9 + [test_loss])
                history["test_accuracy"].extend([None] * 9 + [test_acc])

    return model, history



def train_robust(robustness_level: int,
                 epochs: int = 20,
                 batch_size: int = 32,
                 lr: float = 1e-3,
                 save_history: bool = True,
                 device: torch.device | None = None):
    my_device = device or get_default_device()
    if robustness_level == 0:
        model, history = _no_robust_training(epochs=epochs, 
                                             batch_size=batch_size, 
                                             lr=lr, 
                                             save_history=save_history,
                                             device=my_device)
    elif robustness_level == 1:
        model, history = _augmented_training(epochs=epochs,
                                             batch_size=batch_size,
                                             lr=lr,
                                             save_history=save_history,
                                             device=my_device)
    elif robustness_level == 2:
        model, history = _adversarial_training(epochs=epochs,
                                               batch_size=batch_size,
                                               lr=lr,
                                               save_history=save_history,
                                               device=my_device)
    else:
        raise NotImplementedError(f"{robustness_level} robustness level not implemented yet.")

    if save_history:
        timestamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_filename = f"belgium_tsc_64x64_{robustness_level}robust_{timestamp}.pickle"
        os.makedirs('logs', exist_ok=True)
        with open(os.path.join('logs', log_filename), 'wb') as handle:
            pickle.dump(history, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return model



if __name__ == '__main__':
    args = parse_arguments()
    BATCH_SIZE: int = args.batch
    EPOCHS: int = args.epochs
    LEARNING_RATE: float = args.lr
    ROBUSTNESS_LEVEL: int = args.robustness
    DEVICE = torch.device(args.device) if args.device else None

    robustness_levels = {
        0:  'basic',
        1:  'augmented',
        2:  'adversarial'
    }
    if ROBUSTNESS_LEVEL not in robustness_levels:
        raise ValueError(f"Unsupported robustness level: {ROBUSTNESS_LEVEL}")
    
    model = train_robust(
        ROBUSTNESS_LEVEL,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        device=DEVICE
    )
    tag = robustness_levels[ROBUSTNESS_LEVEL]
    os.makedirs('weights', exist_ok=True)
    torch.save(
        model.state_dict(), 
        os.path.join('weights', f"belgium_tsc_64x64_{tag}.pt")
    )