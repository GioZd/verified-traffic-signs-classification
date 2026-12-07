import csv
import os
from pathlib import Path
from typing import Any, Callable

import torch
from torchvision.transforms import v2
from torch.utils.data import Dataset

from PIL import Image


class ImgAnnotations:
    def __init__(
        self,
        *annotation_files: str,
        **kwargs: Any,
    ) -> None:
        """Build a dictionary of lists from annotation file(s).

        Args
        ----
        *annotation_files : str
            Tabular text file path or paths containing the name of the image file,
            the class label and other information (e.g. segmentation).
        **kwargs
            Keyword arguments to pass to built-in csv parser ``csv.DictReader``.
            E.g., ``delimiter=';'``.
        """
        self.img_annotations: dict[str, list[Any]] = {}
        self.total_size = 0

        for ann_file in annotation_files:
            with open(ann_file, "r", newline="", encoding="UTF-8") as csvfile:
                reader = csv.DictReader(csvfile, **kwargs)
                if reader.fieldnames:
                    for field in reader.fieldnames:
                        if field not in self.img_annotations:
                            # Backfill with None for rows already read from earlier files
                            self.img_annotations[field] = [None] * self.total_size

                for row in reader:
                    for field, series in self.img_annotations.items():
                        # Default to None if this column is absent in the current file/row
                        series.append(row.get(field, None))
                    self.total_size += 1

        if not self.img_annotations:
            raise IndexError("No annotation columns found across the provided files")


    def __len__(self) -> int:
        return self.total_size

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Row selection."""
        return {
            field: series[idx] for field, series in self.img_annotations.items()
        }

    def select_field(self, field: str):
        """Column selection."""
        return self.img_annotations[field]
        

def get_labels_from_annotations(file_paths: list[str], 
                                img_annotations: ImgAnnotations,
                                path_col_name: str = 'Filename',
                                label_name: str = 'ClassId',
                                agg_rule: Callable[[Any], Any] | None = None) -> list[Any]:
    """Associate files (paths to images) to their class label (or other target).
    
    Args
    ----
    file_paths : list[str]
        list of paths to images.
    img_annotations : ImgAnnotations
        annotation files aggregated in dictionary of lists.
    label_name : str
        the name the target is identified with in the annotation files.
    agg_rule : callable(Any) -> Any
        a function that maps labels to other values. Here Any is usually integer 
        both in input and in output. E.g., a non-injective map that aggregates similar or rare
        class labels. Suggestion: `lambda x: int(x)`. Default is the identity.

    Returns
    -------
    labels: list[Any]
        list of numeric (or other type) value.
    """
    if not agg_rule:
        agg_rule = lambda x: x # identity

    labels = []

    ann_paths = img_annotations.select_field(path_col_name)
    ann_labels = img_annotations.select_field(label_name)
    for path in file_paths:
        img_id = os.path.basename(path)
        try:
            first_idx = ann_paths.index(img_id)
        except ValueError:
            labels.append(-1) # indicates no label
        else:
            labels.append(
                agg_rule(ann_labels[first_idx])
            )

    return labels
        
    
class ImageDataset(Dataset):
    def __init__(self, file_paths: list[str], labels: list[int] | None = None, transform=None):
        """
        Args
        ----
        file_paths : list
            List of paths to the JPG images.
        labels : list, optional
            Corresponding labels for the images.
        transform : callable, optional
            Optional transform to be applied on a sample.
        """
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform or v2.Compose([
                                        v2.ToImage(), 
                                        v2.ToDtype(torch.float32, scale=True)
                                    ])

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        if self.labels:
            label = torch.tensor(self.labels[idx], dtype=torch.int16)
            return image, label
        else:
            return image