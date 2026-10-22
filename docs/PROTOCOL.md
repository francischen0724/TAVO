# Protocol and implementation choices

The camera-ready main paper and Supplement Sections A-B are the specification.
`tavo_release/protocol.py` defines training and search defaults. Non-test
configs are checked against those dictionaries. No checkpoint or criterion selection accesses
held-out test data; only the explicit `evaluate --split target_test` command does.

## Data splits

| Target | Train | Val | Test | Source |
|---|---:|---:|---:|---:|
| BraTS C4 | 10 | 5 | 15 | 1221 |
| BraTS C5 | 12 | 10 | 25 | 1204 |
| BraTS TCGA_LGG | 15 | 10 | 40 | 1186 |
| BraTS TCGA_GBM | 27 | 15 | 60 | 1149 |
| MAMA-MIA NACT | 13 | 6 | 45 | 1442 |
| MAMA-MIA ISPY1 | 34 | 17 | 120 | 1335 |
| MAMA-MIA DUKE | 58 | 25 | 208 | 1215 |
| MAMA-MIA ISPY2 | 196 | 28 | 756 | 526 |

OfficeHome uses 3 training and 2 validation images per class, with all remaining
target images reserved for testing. The generator sorts IDs, uses Python's
`random.Random(2026)` to shuffle, takes the exact requested counts, and writes
sorted immutable manifests with SHA256 provenance. The paper gives the split seed
and counts but not a complete RNG/ID-order contract. Exact historical manifests,
when available, take precedence over claims of reconstructed identity.

## Evidence

The initial state is deterministic under `init_seed: 2026`. Each proxy/refinement
and final run rebuilds this state before setting its training seed. ADE20K and
ImageNet pretrained parameters are loaded before dataset-specific heads are
initialized. OfficeHome pins torchvision ImageNet1K V2.
nnU-Net starts from its native initialized network. The supplement
does not prescribe the numerical initialization seed; 2026 is an explicit release
choice. Training stochasticity uses separate seeds 0/1/2.

Warm-up runs for 5 epochs on source_pool + target_train and saves the final state,
without validation checkpoint selection. BraTS/OfficeHome use their final optimizer
and a 5-epoch cosine horizon; native nnU-Net uses a 5-epoch PolyLR horizon.

BraTS uses an L1 backbone, a 128-channel decoder and a final 1x1 head.
Four-channel adaptation copies RGB kernels and uses their mean for the fourth
channel. All source/query slices contribute to case evidence; backbone GAP vectors
and Dice+CE head gradients are averaged across slices. Training skips background-only
slices; evaluation includes every slice.

MAMA-MIA uses native nnU-Net 2D training transforms, deep supervision and optimizer.
For deterministic evidence, all slices are covered by nonoverlapping tiles at the
plan's patch size, with zero-padding at boundaries. The last encoder feature map is
globally averaged. Gradients are restricted to segmentation-head parameters (not
arbitrary decoder blocks); unused deep heads contribute zero. Evidence gradients
use Dice+CE on the highest-resolution output. A single CountSketch map (4096 bins,
seed 2026) is shared across all cases before case averaging. The supplement does not
specify a tiling strategy, sketch width, or hash implementation; these are recorded
release choices. Native deep-supervision loss remains in actual nnU-Net training.

## Shared medical criterion adapters

| Criterion | Implemented adapter |
|---|---|
| RDS | Maximum cosine similarity to target-training embeddings |
| LESS | Target-training gradient cosine, softmax(beta=20)-weighted mean; case evidence before ranking |
| ORIENT | Facility-location mutual information, nonnegative feature cosine, eta=1 |
| GradMatch | Greedy gradient matching with nonnegative least-squares refitting |
| CRAIG | Facility location over source-gradient max-distance-minus-Euclidean similarity |
| KMeans | Budget clusters, n_init=10, unique nearest-centroid representatives |
| KCenter | Farthest-first; initialize with point closest to source mean |
| Diversity | Farthest-first; initialize from a seeded random source point |

Ties use sorted case identifiers. KMeans centroids are traversed lexicographically.
Greedy methods return an ordered budget-length prefix; the tail receives the
average unused rank `(B+1+N)/2`. Utilities receive average tied ranks. Normalized
valuation is `(N-rank)/(N-1)`, with a singleton convention of 1.

OfficeHome applies its eight adapters separately per class. MomentMatching and
GradMatch use greedy feature/gradient mean matching; GLISTER uses a one-step head
approximation with target-training gradient refresh after each greedy selection.
ORIENT uses gradient-space FLMI. Class balancing happens after fusion as top-b per
class. These are explicit adapters; no fallback silently substitutes a different
criterion when a dependency is unavailable.

## Search and reporting

CMA-ES updates a full covariance distribution using pycma. Samples are clipped
nonnegative and normalized; an all-zero vector maps to uniform. The public
sampling seed 0 maps to pycma seed 1 because pycma treats seed 0 as nondeterministic.
The Gaussian sampler owns a private NumPy random stream, so resetting neural-network
training seeds cannot change CMA sampling in later generations.
The 8 corners and uniform candidate precede 12 populations of 20 candidates.
Top 8 distinct normalized weight vectors are re-evaluated from fresh initialization
for seeds 0/1/2; the median final-checkpoint validation utility chooses the winner.
An identical subset from different weights is still evaluated under the specified
schedule; it is not used as a score-only shortcut.

The supplement specifies proxy update budgets but not the learning-rate scheduler's
time unit. This release uses cosine (BraTS/OfficeHome) or PolyLR with exponent .9
(MAMA-MIA) across the actual 500/1500 updates. Final training keeps the specified
epoch-based schedules. This prevents unintended cosine cycling on small OfficeHome
subsets and is an explicit implementation choice, not a recovered historical detail.

BraTS fitness is case-macro mean Dice over ET/TC/WT, reconstructed by accumulating
intersections and denominators across all case slices. MAMA-MIA uses native sliding
window inference (half-patch steps, Gaussian weighting, standard 2D mirroring) on
every validation case and averages foreground Dice. Empty/empty regions score 1.
OfficeHome uses full-support accuracy. Final-training checkpoints are selected by
these validation metrics; proxy fitness uses only the final 500/1500-update state.

The release covers the core selection workflow. HD95, domain-adaptation,
active-learning and additional ablation experiments are outside its scope.
Full paper-table numerical reproduction has not been completed with this release.
