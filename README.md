# TAVO

**Target-Aware Source Curation for Budgeted Cross-Center Tumor Segmentation**

TAVO selects a fixed-budget source subset for a new target domain. It combines
target-conditioned and source-structural criteria in a shared rank space, then
uses CMA-ES and target-validation feedback to learn fusion weights. The selected
data are used by the downstream learner without changing its architecture or loss.

This repository supports **BraTS 2021** (EfficientViT-Seg-L1), **MAMA-MIA**
(nnU-Net 2D), and the **OfficeHome** classification control (ResNet50).
Criterion evidence comes from a frozen warm-up model trained on source and target
training data. Candidate and final models restart from the same initialization;
target validation is reserved for fusion and checkpoint selection.

## Installation

Tested with Python 3.10/3.11 and PyTorch 2.9.0. Use an isolated environment:

```bash
git clone https://github.com/francischen0724/TAVO.git
cd TAVO
python -m pip install -e ".[training,test]"
bash scripts/install_efficientvit.sh
```

## Data preparation

Obtain the datasets separately, then edit the paths in `configs/brats.yaml`,
`configs/mamamia.yaml`, or `configs/officehome.yaml`. Each target needs source,
target-train, target-validation and target-test manifests. BraTS also requires
the ADE20K-pretrained L1 weights; MAMA-MIA uses a shared nnU-Net 2D plan.
See [data preparation and splits](docs/USAGE.md#data-and-immutable-splits).

## Run TAVO

The pipeline runs warm-up, evidence extraction, criterion scoring, fusion search
and final training. Example for BraTS C5 with a 50-case source budget:

```bash
bash scripts/run_pipeline.sh configs/brats.yaml runs/C5_B50 50
```

Run on an allocated GPU. On Slurm, use [separate dependent stages](docs/USAGE.md#slurm-jobs)
because the full pipeline can exceed one job's walltime.

Use the corresponding config for MAMA-MIA or OfficeHome. Medical budgets are
patient cases; OfficeHome budgets are images per class. Final training defaults
to seeds 0, 1 and 2. See [individual commands, evaluation and baselines](docs/USAGE.md#warm-up-evidence-criteria-tavo-final-training).

## Validation and scope

```bash
python -m pytest -q
python -m tavo_release verify-real --config configs/brats.yaml --output runs/real_check
```

The release covers core TAVO, fixed selectors, Random and ERM. Short integration
tests verify execution; full paper-table numerical reproduction has not been
completed with this release. See the [validation record](docs/VALIDATION.md)
and [protocol and implementation choices](docs/PROTOCOL.md).
