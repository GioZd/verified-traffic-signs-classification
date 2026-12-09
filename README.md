# Robust Traffic Sign Classifier
## Formal Verification of CNN Soundness against Patch Perturbation of Images

**Safe and Verified AI course at University of Trieste (prof. Laura Nenzi)**

by Renee Nguyen, Giovanni Zedda

A.Y. 2026-2027

### Setup

1. Install in your environment the dependencies listed in the `pyproject.toml` file. You can use the `uv` tool.
2. Execute from the root of the project the python script `scripts/download_data.py` to get the data used. ~250MB disk space required.
3. If needed, install the repo in editable mode with 
```{bash}
uv pip install -e .
```

### About the Data

Data are Belgian traffic signs images downlaoded from [https://btsd.ethz.ch/shareddata/](https://btsd.ethz.ch/shareddata/) academic mirror. 
~4500 training images and ~1500 testing images are present in the dataset. 
Data preprocessing includes a change of size to 64x64 and grouping the 62 distinct labels into new 5 categories 
(warning signs, priority signs, mandatory signs, prohibitionary signs and indication signs)


### ToDo List
- Verification script:
    1. Define the property properly.
    2. Define and try one or more adversarial attacks.
    3. Run the verifier -> Verified, Falsified, Timeout.
    4. Iterate over ~100 pictures from the testing set and count the proportion of each outcome.
    5. Show the Falsified pictures.

- Robust training
    1. `--robustness 0` trains a model with standard training (implemented).
    2. `--robustness 1` trains a model with data augmentation and dropout rate = 0.2.
        data augmentation could be selecting a random patch 
        (even bigger than the verification patch size, e.g., 
        must verify 4x4 patches perturbation, 
        then substitute with random noise 8x8 patches, or multiple sparse 4x4 patches).
    3. `--robustness 2` trains a model with adversarial training.

- Adversarial attacks
    1. Define one or more kinds of adversarial attacks.
    2. Use them in adversarial training.
    3. Measure standard accuracy and adversarial accuracy of all models.
    4. Use the adversarial attack before verification, because it should be quicker.


### AI Policy (a reminder)

Gemini (Auto) was used with the following purposes:
- make `scripts/download_data.py`: a short and clear script that helps with reproducibility, 
but outside the scope of the project;
- propose some heuristics we hadn't thought of: 
e.g., in PGDAttack it sets some starting point to some deterministic or edge values;
- help with leveraging `torch` features that parallelize code neatly: 
  e.g., `pgd_patch_batch` in `scripts/training.py` is AI prototyped;
- spot implementation mistakes: e.g., in `scripts/falsify.py` the verification loop was initially only over the diagonal but AI noticed it.
- get topic advice: e.g., "Is x a good idea? Why x is better than y?";
- augmented web search and documentation browsing: e.g., "Find traffic sign datasets suitable for [...]";
- help with `git` and dependencies structures;


No agentic coding or vibe coding were used. Every single line was reviewed.

Reports and `README.md` are entirely made by the authors.

The choices of the algorithm for verification is the authors'

---
Renee Nguyen, MSc student in Data Science and Artificial Intelligence 

Giovanni Zedda, MSc student in Data Science and Artificial Intelligence 

University of Trieste, December 2026

---
Copyright (c) 2026 R. Nguyen, G. Zedda