# Validation

Checks performed on 2026-10-21. These checks test execution and protocol invariants;
they do not establish numerical agreement with the paper's result tables.

## Regression and synthetic integration

Sixteen regression tests pass on Windows and CARC. Coverage includes rank ties,
greedy prefixes, class-balanced budgets, all eight medical criteria at budget 500,
split overlap, CountSketch linearity, per-image Dice, rejection of validation-trained
evidence, checkpoint/configuration mismatches and safe evidence output handling.
The CMA test verifies the 249 coarse plus 24 refinement training calls, seed/median
aggregation and independence from neural-training RNG resets. It uses a test
evaluator; this is not a full GPU search.

The synthetic integration command exercises EfficientViT-Seg-L1, nnU-Net 2D and
ResNet50 through warm-up, extraction, eight criteria, 19 reduced search/refinement
runs, final training and checkpoint reload. It uses small synthetic inputs and
explicit engineering configurations. These outputs cannot be loaded by a paper
configuration.

## Real-data GPU checks

The public `verify-real` command uses the configured model, input dimensions, batch
size and optimizer. Each run performs two training probes (2 and 3 updates) with
the complete target-validation support, followed by reduced-support warm-up,
extraction, criterion scoring and a 19-run search/refinement workflow. It then
trains the selected subset for one epoch and reloads the best checkpoint.

| Dataset / target | Job | GPU | Full validation in probes | Final updates | Reload |
|---|---|---|---:|---:|---|
| BraTS C5 | 13293644_0 | A40 | 10 cases | 55 | Passed |
| MAMA-MIA NACT | 13293644_1 | V100 32 GB | 6 cases | 250 | Passed |
| OfficeHome Art | 13293644_2 | A40 | 130 images | 1 | Passed |

All three jobs completed with exit code 0. The final-training and reload checks
use reduced validation support: one case for each medical dataset and two images
for OfficeHome. Their reports distinguish this from the full-validation probes.
Test images are not used by `verify-real`.

All completed runs check that proxy models share their initialization hash and that
training changes model parameters. MAMA-MIA uses sliding-window validation with
Gaussian weighting and 2D mirroring. OfficeHome uses ImageNet1K V2 initialization.

## Environment and installation

CARC: Python 3.10.16, PyTorch 2.9.0, torchvision 0.24.0, nnunetv2 2.6.2,
dynamic-network-architectures 0.4.2, cma 4.4.1, NumPy 1.26.4, SciPy 1.15.3,
scikit-learn 1.7.2, batchgenerators 0.25.1, batchgeneratorsv2 0.3.0 and blosc2 3.10.2.
The Windows checks use Python 3.11. GPU jobs request one GPU, 8 CPUs and 64 GB RAM.

Editable installation and wheel construction have been checked. The pinned upstream
EfficientViT version loads the ADE20K L1 checkpoint used in the GPU checks and
produces finite outputs. That local checkpoint's SHA256 is
`ec317c8b59682755642f0ceba3d0557047aa4b2d8377d607f0bfe1eb657ac330`.

## Remaining numerical validation

The full 5-epoch warm-up, 500/1500-update search, 20/100/30-epoch final training and
three-seed paper-table experiments have not been rerun with this release. Real-data
GPU checks cover one target per dataset. All twelve target configurations have
validated split counts; this does not imply a completed GPU experiment per target.

The split generator follows seed 2026 and the supplement's counts. Exact historical
case identity requires the archived experiment manifests. Some criterion parameters
and evidence-extraction details are implementation choices rather than values fixed
by the supplement; these are listed in [PROTOCOL.md](PROTOCOL.md).
