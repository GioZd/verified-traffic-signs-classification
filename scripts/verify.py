import glob
import os
from typing import Literal

import torch
from torchvision.transforms import v2

from robust_cnn_tools import (
    ImageDataset,
    ImgAnnotations,
    get_labels_from_annotations
)

from verification_tools import Verifier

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
    crop_transformation = v2.Compose([
        v2.ToImage(),
        v2.Resize((64, 64), antialias=True, interpolation='bilinear'),
        v2.ToDtype(torch.float32, scale=True)
    ])
    dataset = ImageDataset(ppm_paths, labels, transform=crop_transformation)
    return dataset



if __name__ == '__main__':
    ...

