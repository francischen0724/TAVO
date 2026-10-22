# Usage

Run the commands below from the repository root.

Target-Aware Source Curation for Budgeted Cross-Center Tumor Segmentation.

TAVO (Target-Aware Valuation Optimization) selects a budgeted source subset by
fusing criterion rankings using target-validation feedback. This repository contains
the core workflow for BraTS and MAMA-MIA, with OfficeHome as a classification control:
warm-up, evidence extraction, criterion scoring, CMA-ES search and final training.
Training and search defaults follow the camera-ready paper and supplement.

## Install

Tested with Python 3.10 and 3.11. Create an isolated environment, install PyTorch
appropriate for your GPU, then install the package:

```bash
python -m pip install torch==2.9.0 torchvision==0.24.0
python -m pip install -e ".[training,test]"
bash scripts/install_efficientvit.sh
python -m tavo_release --help
```

EfficientViT is an upstream dependency. The install script pins its revision.
BraTS requires the EfficientViT-L1 ADE20K checkpoint from the
[upstream segmentation model table](https://github.com/mit-han-lab/efficientvit/blob/bd2f02695c7c6da942a1a3177bdc89a417286fcf/applications/seg.md#ade20k).
Save it locally and set `pretrained_weights` in the config.
OfficeHome loads torchvision's ResNet50 ImageNet1K V2 weights.
MAMA-MIA uses native nnU-Net v2.6.2 with scratch initialization and a supplied 2D plan.

## Data and immutable splits

Copy the appropriate template in `configs/` and set the data, split and weight
paths. Paths **inside YAML** are relative to the YAML file; command-line paths are
relative to the current directory.

Each split directory contains `source_pool.txt`, `target_train.txt`,
`target_val.txt`, and `target_test.txt`. Medical files contain one case ID per line.
OfficeHome files contain `relative/image/path.jpg integer_class`, with labels 0-64.
`check` validates manifest counts, duplicates and overlap. Data files are checked
when the corresponding loader opens them.

For new splits, provide a CSV with `case_id,domain` (plus `label` for OfficeHome):

```bash
python -m tavo_release split --dataset brats --target C5 --domain-csv data/brats_domains.csv --output splits/brats/C5
python -m tavo_release check --config configs/brats.yaml
```

The splitter uses seed 2026 and the **explicit counts** in Supplement Tables 6-8;
it does not use a generic 2:1:7 ratio. Existing split folders are never overwritten.
Exact historical reproduction requires the archived experiment manifests. A new
seed-2026 split with matching counts does not prove identity with historical cases.

BraTS input is nnU-Net-preprocessed axial slices, `imagesTr/CASE_slice000.npy`
(H,W,4) and `labelsTr/CASE_slice000.npy` or `CASE_slice000_seg.npy` (H,W).
The loader checks image/label pairing, normalizes each slice, and resizes to 512x512.
Set `brats_raw_label4: true` only for masks retaining original BraTS label 4.
Training skips background-only slices; evidence and evaluation include all slices.

MAMA-MIA input is a native nnU-Net preprocessed dataset containing `dataset.json`,
`nnUNetPlans.json`, and the plan's 2D data directory. Three DCE channels are required.
The same plan and preprocessing must be used across budgets and methods. Standard
nnU-Net raw-format data can be preprocessed through the public entrypoint:

```bash
python -m tavo_release preprocess --raw data/nnUNet_raw --preprocessed data/nnUNet_preprocessed --results runs/nnUNet --dataset-id 1303
python -m tavo_release export-brats --preprocessed data/nnUNet_preprocessed/Dataset001_BraTS/nnUNetPlans_2d --output data/brats_slices
```

`preprocess` executes native nnU-Net planning/preprocessing with integrity checks.
Raw datasets must already follow nnU-Net's channel/label naming conventions.
For evaluation cases absent from a training cache, preprocess them with the same
saved plan; do not silently substitute arrays generated under another plan.

## Warm-up, evidence, criteria, TAVO, final training

The commands below use BraTS C5. For MAMA-MIA, replace the config with
`configs/mamamia.yaml`; the workflow and eight medical criteria are identical.

```bash
python -m tavo_release warmup --config configs/brats.yaml --output runs/C5_warmup
python -m tavo_release extract --config configs/brats.yaml --checkpoint runs/C5_warmup/seed2026/final.pt --output runs/C5_evidence.npz
python -m tavo_release score --config configs/brats.yaml --evidence runs/C5_evidence.npz --budget 50 --output runs/C5_rankings_B50.json
python -m tavo_release search --config configs/brats.yaml --rankings runs/C5_rankings_B50.json --budget 50 --output runs/C5_search_B50
python -m tavo_release train --config configs/brats.yaml --selection runs/C5_search_B50/selection_50.txt --output runs/C5_final_B50
python -m tavo_release evaluate --config configs/brats.yaml --checkpoint runs/C5_final_B50/seed0/best.pt --split target_test --output runs/C5_final_B50/seed0/test.json
```

Repeat final evaluation for seeds 1 and 2. Use `--budget 150`, `250`, or `500`
with a newly computed ranking file. The frozen evidence is shared across budgets.
OfficeHome uses the same commands with `configs/officehome.yaml`; its budget is
**images per class** (`b=1,3,5,8,15,25,40`), yielding `65b` source images.

Fixed-selector and ERM baselines use the same trainer:

```bash
python -m tavo_release select --config configs/brats.yaml --method random --budget 50 --seed 0 --output runs/random_B50.txt
python -m tavo_release select --config configs/brats.yaml --method craig --rankings runs/C5_rankings_B50.json --budget 50 --output runs/craig_B50.txt
python -m tavo_release train --config configs/brats.yaml --selection runs/random_B50.txt --output runs/random_B50
python -m tavo_release train --config configs/brats.yaml --selection target-only --output runs/target_only
python -m tavo_release train --config configs/brats.yaml --selection full --output runs/full_source_plus_target
python -m tavo_release train --config configs/brats.yaml --selection full --source-only --output runs/source_only
```

## Protocol enforced by the code

| Component | Setting |
|---|---|
| Evidence checkpoint | Fixed epoch 5; Target + Full Source; train only |
| Medical criterion order | RDS, LESS, ORIENT, GradMatch, CRAIG, KMeans, KCenter, Diversity |
| Candidate/final initialization | Common theta_init; never the evidence checkpoint |
| CMA-ES | 8 corners + uniform; 12 generations; population 20; parents 10; sigma 0.30 |
| Coarse fitness | Final checkpoint after 500 updates; seed set [0] |
| Refinement | Top 8 distinct weights; 1500 updates; seeds [0,1,2]; median fitness |
| Validation | Full target-validation support, without subject subsampling |
| BraTS final | 20 epochs; batch 4; AdamW 1e-4; wd 1e-5; cosine min 1e-6; Dice+CE |
| MAMA-MIA final | 100 epochs; batch 16; SGD .01; momentum .99; Nesterov; wd 3e-5; PolyLR; 250/50 iterations; deep supervision; foreground .33 |
| OfficeHome final | 30 epochs; batch 64; AdamW 3e-4; wd 1e-4; cosine |

A standard search executes 249 coarse and 24 refinement training runs. Every run
records its initial/final parameter hash, update count and validation results.
Final training selects the best epoch by full target validation. Held-out test
evaluation is a separate explicit command. Evaluation expects a checkpoint produced
by this release and checks its dataset, target and model/preprocessing signature.

Evidence is extracted from images rather than requiring historical intermediate
files. Both medical datasets use case-averaged backbone embeddings and segmentation
head gradients; MAMA-MIA applies a shared deterministic CountSketch. Cache metadata
records the checkpoint hash, split lists, model and preprocessing configuration. Greedy
prefixes preserve their native order, utility ties use average ranks, and the
unlisted tail has one common lower rank. Fusion ties resolve by case identifier.

Implementation choices not numerically specified by the supplement are documented
in [PROTOCOL.md](PROTOCOL.md), including kernel parameters, gradient projection,
warm-up initialization, and evidence tiling. These choices must not be mistaken
for verified identity with unavailable historical intermediate artifacts.

## Slurm jobs

On CARC, activate the training environment and submit from the repository root.
Keep the 36-hour resource template **per stage**: a complete warm-up, evidence,
search and three-seed final experiment can exceed one allocation's walltime.
Dependency-linked jobs start only after the preceding stage succeeds:

```bash
ACCOUNT=your_account
CONFIG=/absolute/path/to/your/config.yaml
OUTPUT=/absolute/path/to/new/experiment
BUDGET=50
j1=$(sbatch --parsable --account="$ACCOUNT" scripts/slurm_pipeline.sbatch "$CONFIG" "$OUTPUT" "$BUDGET" warmup)
j2=$(sbatch --parsable --account="$ACCOUNT" --dependency="afterok:$j1" scripts/slurm_pipeline.sbatch "$CONFIG" "$OUTPUT" "$BUDGET" evidence)
j3=$(sbatch --parsable --account="$ACCOUNT" --dependency="afterok:$j2" scripts/slurm_pipeline.sbatch "$CONFIG" "$OUTPUT" "$BUDGET" search)
sbatch --account="$ACCOUNT" --dependency="afterok:$j3" scripts/slurm_pipeline.sbatch "$CONFIG" "$OUTPUT" "$BUDGET" train
```

The template requests one GPU, 8 CPUs and 64 GB RAM. Full experiments were not
submitted as part of the short integration checks below. Held-out test evaluation
remains a separate command after training.

## Tests and scope

```bash
python -m pytest -q
python -m tavo_release smoke --output runs/synthetic_check --device cuda
python -m tavo_release verify-real --config configs/brats.yaml --output runs/real_check
```

The smoke command runs actual EfficientViT, nnU-Net and ResNet50 updates, extraction,
all eight criteria, CMA-ES, refinement, final training and checkpoint evaluation
on small synthetic data. It explicitly marks its output as an engineering test.
Paper configurations reject these caches. See [VALIDATION.md](VALIDATION.md) for the latest
real-data validation scope and remaining numerical reproduction requirements.

The package exposes TAVO, fixed criteria, Random-B, source-only, target-only and
target-plus-full-source ERM. Evaluation reports Dice for segmentation and accuracy
for OfficeHome. HD95, domain-adaptation baselines, active learning and additional
paper ablations are not included. Full paper-table numerical reproduction has not
been completed with this release.

Datasets, pretrained weights, machine-specific configurations and training outputs
are not distributed. Protocol details and implementation choices are documented
in [PROTOCOL.md](PROTOCOL.md); executed checks are in
[VALIDATION.md](VALIDATION.md).
