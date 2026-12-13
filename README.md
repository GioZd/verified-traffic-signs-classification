# Robust Traffic Sign Classifier
## Formal Verification of CNN Soundness against Patch Perturbation of Images

**Safe and Verified AI course at University of Trieste (prof. Laura Nenzi)**

by Renee Nguyen, Giovanni Zedda

A.Y. 2026-2027

### Setup

1. Install in your environment the dependencies listed in the `pyproject.toml` file. You can use the `uv` tool with `uv sync`.
2. Install the repo in editable mode with 
```{bash}
uv pip install -e .
```
3. Execute from the root of the project the python script `scripts/download_data.py` to get the data used. ~250MB disk space required.


### About the Data

Data are Belgian traffic signs images downlaoded from [https://btsd.ethz.ch/shareddata/](https://btsd.ethz.ch/shareddata/) academic mirror. 
~4500 training images and ~1500 testing images are present in the dataset. 
Data preprocessing includes a change of size to 64x64 and grouping the 62 distinct labels into new 5 categories 
(warning signs, priority signs, mandatory signs, prohibitionary signs and indication signs)

### Reproducibility
- `tests` folder contains scripts for internal development.
- `scripts/training.py` has been used to train the models in the `weights` folder with three different degrees of robustness.
- Run `scripts/falsify.py` to show the results of an adversarial attack on the test dataset.
- Run `scripts/verify.py --limit [n. test samples]` to highlight how many samples were verificated, how many falsified and how many failed the verification process in reasonable time. 
- Run `scripts/verify.py --algorithms lirpa abcrown --limit [n. test samples] --timeout [time in sec.]` to approach complete verification, at a cost of much longer time

### AI Policy 
as reported in the report.

Gemini (Auto) was used limited to the following purposes:

- make `download_data.py`: a short and clear script that helps with reproducibility, but outside the scope of the project;
- item make a script for figure 4 in report;
- code review and bug fixing;
- as a consequence of code review, we accepted some heuristics we hadn't thought of: in particular PGDAttack sets some starts to some deterministic or edge values;
- extended web seach and documentation browsing;
- help with leveraging torch features that parallelize code neatly: e.g., `pgd_patch_batch` in `scripts/training.py` is AI prototyped;
- some help with `auto-LiRPA` related code in `verifiers.py`;
- writing and iterative debugging of `AlphaBetaCROWN2Backend` (copied from `AlphaBetaCROWNBackend`);
- writing some context manager that silences abCROWN infologging;
- help with git and dependencies management;
- very minimal LaTeX help (spacing and font size).

No agentic coding was used. Every single non-bloat line was reviewed.
Reports and \verb|README.md| are entirely made by the authors.

---
Renee Nguyen, MSc student in Data Science and Artificial Intelligence 

Giovanni Zedda, MSc student in Data Science and Artificial Intelligence 

University of Trieste, December 2026

---
Copyright (c) 2026 R. Nguyen, G. Zedda