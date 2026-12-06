import glob
import os
import time

import matplotlib.pyplot as plt

import torch
from torchvision.transforms import v2

from robust_cnn_tools import (
    ImageDataset,
    ImgAnnotations,
    get_labels_from_annotations
)
from timer_decorator import timer


@timer
def test_img_annotations_loader():
    file_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.csv')
    )
    print(*(file_paths[:3]), '...', sep=', ', end='\t')
    print(f"({len(file_paths)} paths found.)")
    img_annotations = ImgAnnotations(*file_paths, delimiter=';')
    print(f"{len(img_annotations) = } (should be around 4500)")
    print(f"{img_annotations[0]} = ")
    print(f"Roi.Y1 target = {img_annotations.select_field('Roi.Y1')[:3]}, ...")


@timer
def test_get_labels_from_annotations():
    csv_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.csv')
    )
    ppm_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.ppm')
    )
    img_annotations = ImgAnnotations(*csv_paths, delimiter=';')
    labels = get_labels_from_annotations(
        ppm_paths, img_annotations, agg_rule=lambda x: int(x)
    )
    print("First 20 labels:", labels[:20])


@timer
def load_n_pictures(n: int, dataset: ImageDataset):
    for i in range(n):
        x = dataset[i]


@timer
def test_only_picture_loader():
    ppm_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.ppm')
    )

    dataset = ImageDataset(ppm_paths)
    print(f"{len(dataset) = }")
    load_n_pictures(1000, dataset)

    x = dataset[1000]
    assert isinstance(x, torch.Tensor), (
        'In `test_only_picture_loader` function'
         ' __getitem__ must return a tensor'
    )
    img = x.detach().cpu()
    img_hwc = img.permute(1, 2, 0).numpy()
    
    plt.figure()
    plt.imshow(img_hwc)
    plt.axis("off")
    plt.show()


@timer
def test_picture_label_loader():
    csv_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.csv')
    )
    ppm_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.ppm')
    )
    img_annotations = ImgAnnotations(*csv_paths, delimiter=';')
    labels = get_labels_from_annotations(
        ppm_paths, img_annotations, agg_rule=lambda x: int(x)
    )
    dataset = ImageDataset(ppm_paths, labels)
    print(f"{len(dataset) = }")
    load_n_pictures(1000, dataset)

    fig, axes = plt.subplots(4, 5, figsize=(12, 9))

    for i in range(4):
        for j in range(5):
            x, lab = dataset[0+4*i+j]
            assert isinstance(x, torch.Tensor), 'x must be a Tensor'
            assert isinstance(lab, torch.Tensor), 'lab must be a Tensor'
            img = x.detach().cpu()
            img_hwc = img.permute(1, 2, 0).numpy()
            axes[i, j].imshow(img_hwc)
            axes[i, j].axis('off')
            axes[i, j].set_title(f"ClassId: {lab.item()}\n"
                                 f"(img shape {tuple(x.shape)})", fontsize=7)

    plt.axis("off")
    plt.show()

@timer
def test_picture_label_loader_change_agg():
    csv_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.csv')
    )
    ppm_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.ppm')
    )
    img_annotations = ImgAnnotations(*csv_paths, delimiter=';')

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
        if lab in {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16}:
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
        
    labels = get_labels_from_annotations(
        ppm_paths, img_annotations, agg_rule=categorize_signs
    )
    dataset = ImageDataset(ppm_paths, labels)
    print(f"{len(dataset) = }")
    load_n_pictures(1000, dataset)

    fig, axes = plt.subplots(4, 5, figsize=(12, 9))

    for i in range(4):
        for j in range(5):
            x, lab = dataset[0+4*i+j]
            assert isinstance(x, torch.Tensor), 'x must be a Tensor'
            assert isinstance(lab, torch.Tensor), 'lab must be a Tensor'
            img = x.detach().cpu()
            img_hwc = img.permute(1, 2, 0).numpy()
            axes[i, j].imshow(img_hwc)
            axes[i, j].axis('off')
            axes[i, j].set_title(f"ClassId: {lab.item()}\n"
                                 f"(img shape {tuple(x.shape)})", fontsize=7)

    plt.axis("off")
    plt.show()

@timer
def test_picture_label_loader_with_crops():
    csv_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.csv')
    )
    ppm_paths = glob.glob(
        os.path.join('data', 'Training', '*', '*.ppm')
    )
    img_annotations = ImgAnnotations(*csv_paths, delimiter=';')
    labels = get_labels_from_annotations(
        ppm_paths, img_annotations, agg_rule=lambda x: int(x)
    )
    crop_transformation = v2.Compose([
        v2.ToImage(),
        v2.Resize((64, 64), antialias=True, interpolation='bilinear'),
        v2.ToDtype(torch.float32, scale=True)
    ])
    dataset = ImageDataset(ppm_paths, labels, transform=crop_transformation)

    fig, axes = plt.subplots(4, 5, figsize=(10, 6))
    for i in range(4):
        for j in range(5):
            x, lab = dataset[0+4*i+j]
            assert isinstance(x, torch.Tensor), 'x must be a Tensor'
            assert isinstance(lab, torch.Tensor), 'lab must be a Tensor'
            img = x.detach().cpu()
            img_hwc = img.permute(1, 2, 0).numpy()
            axes[i, j].imshow(img_hwc)
            axes[i, j].axis('off')
            axes[i, j].set_title(f"ClassId: {lab.item()}\n"
                                 f"(img shape {tuple(x.shape)})", fontsize=7)

    plt.axis("off")
    plt.show()

    

if __name__=='__main__':
    test_img_annotations_loader()
    test_get_labels_from_annotations()
    test_only_picture_loader()
    test_picture_label_loader()
    test_picture_label_loader_change_agg()
    test_picture_label_loader_with_crops()