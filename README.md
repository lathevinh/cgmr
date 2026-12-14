# CGMR: reproducible fingerprint recognition experiments

Code and frozen pretrained models for **Consensus-Guided Direct Minutiae
Restoration for Robust Fingerprint Recognition**.

This repository reproduces the paper's **minutiae restoration / extraction
comparison using a common NBIS recognizer**:

| Method | Probe processing | Gallery processing | Matching |
| --- | --- | --- | --- |
| Raw | MINDTCT | MINDTCT on the original image | BOZORTH3 |
| UNetEnh | Official pretrained FLARE UNetEnh, then MINDTCT | Same gallery | Same BOZORTH3 |
| PriorEnh | Official pretrained FLARE PriorEnh, then MINDTCT | Same gallery | Same BOZORTH3 |
| CGMR with consensus | Direct minutiae prediction, frozen confidence 0.2 | Same gallery | Same BOZORTH3 |
| CGMR without consensus (FVC ablation only) | Direct minutiae prediction, frozen confidence 0.4 | Same gallery | Same BOZORTH3 |

Two CGMR models are provided to **clarify the role of consensus in constructing
training pseudo-targets**:

- **CGMR with consensus** (`models/cgmr/consensus.pt`) is the main method.
  MINDTCT first extracts candidate minutiae from the original source image.
  After registration with other impressions of the same finger, only candidates
  confirmed by at least two supporting impressions become positive pseudo-targets.
- **CGMR without consensus** (`models/cgmr/reference.pt`) is the comparison
  model for the FVC ablation. Instead of consensus-filtered targets, it uses
  **all minutiae extracted by MINDTCT from the original source image** as
  positive pseudo-targets, without requiring cross-impression confirmation.
  These automatic detections replace the filtered target set; they are not
  expert annotations.

The comparison isolates the effect of **consensus filtering of pseudo-targets**.
Both models share the architecture, training budget, full-grid detection
supervision, common source cohort and crop schedule, and the same recognition
protocol. Their checkpoint and confidence selectors use the same validation
procedure independently. The common source cohort and crop fallback remain
consensus-supported in both models so that target filtering is the controlled
difference; this is not an ablation of source eligibility or crop selection.

The SD302b experiment uses only **CGMR with consensus** for frozen transfer,
not the without-consensus comparison model. FLARE is used **only for its released enhancement modules**:
its pose estimation, dense descriptors and score fusion are outside this
controlled NBIS comparison.

**No fingerprint images or minutiae templates are included.** Download data
locally from the publishers. Dataset paths are CLI parameters; all generated
images, templates, pair-level scores and logs must stay **outside this Git
checkout**. Code enforces output/input separation.

## Contents

- `cgmr/`: portable preparation, training and recognition CLI.
- `replication/`: numerical core extracted from the completed experiment
  scripts, retaining the model, registration, target construction, degradation,
  decoding, NBIS matching and statistical implementations.
- `third_party/flare/`: unmodified official FLARE enhancement source and
  configuration at commit `ee735b03669aa0d9e086b50c7d9b1771913a2ba4`.
- `models/`: **five model files** stored with Git LFS and their SHA-256 manifest.
  `Prior.ckpt` is a required component of PriorEnh, not a separate baseline.
- `protocol/fvc-manifest.json`: checksums of the complete manifest and pair
  lists for exact corpus verification; no per-image records.
- `protocol/expected-results.json`: aggregate paper results, without
  participant records or pair-level scores.
- `tests/`: small data-free correctness tests.
- `core-provenance.json`: source provenance for the retained Python definitions.
- [Third-party notices](THIRD_PARTY_NOTICES.md): FLARE and external data terms.

## 1. System requirements

Use Linux (Ubuntu 22.04/24.04, or WSL2 Ubuntu), Python **3.11**, GCC/make and Git
LFS. The original runs use PyTorch **2.5.1 + CUDA 12.4**, NumPy 1.26.4,
Pillow 10.4.0, OpenCV 4.10.0 and SciPy 1.14.1. Dependencies are pinned in
`requirements.txt`.

An NVIDIA GPU is recommended for recognition and required for the original
training implementation. Inference accepts `--device cpu`, but a complete
CPU run can be substantially slower. Use CUDA for the closest comparison to
the original runtime. Hardware, CUDA kernels and compilation environments can
affect bitwise equality; never tune settings on the test sets to compensate.

Reserve substantial disk space **outside the clone**: the FVC archive is about
0.87 GB, SD302b about 4.79 GB, BID about 7.31 GB, and extracted images, NBIS
artifacts and matching chunks require additional space. A working budget of
50 GB or more is prudent. The five checkpoints total approximately 0.54 GB.
Recognition and 2,000-draw bootstrap analysis may take hours; this is not a
small inference demo.

## 2. Clone and install Python dependencies

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs build-essential unzip curl
git lfs install
git clone https://github.com/lathevinh/cgmr.git
cd cgmr
git lfs pull
```

If a download is interrupted, rerun `git lfs pull`. A tiny pointer file is not
a checkpoint. Check `git lfs ls-files` and the verification command below.
Use `git clone` plus Git LFS for the model files; GitHub's **Download ZIP**
may contain only LFS pointers rather than the checkpoint data.
Alternatively, obtain the three FLARE files from the official URLs in
`models/manifest.json`, place them under `models/flare/`, and verify their hashes.

Create an isolated environment; for example, with Miniconda/Miniforge:

```bash
conda create -n cgmr python=3.11 pip -y
conda activate cgmr
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m cgmr --help
python -m cgmr verify-models
python -m unittest discover -s tests -v
```

The editable installation exposes the equivalent `cgmr ...` command. Keep the
clone in place: default model/source paths resolve relative to it.

Check CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

If CUDA is unavailable, install an appropriate NVIDIA driver or use the
official PyTorch CPU wheels and pass `--device cpu` for inference.
Do not use CPU for `train-fvc`; it enforces the original GPU training protocol.
Avoid mixing `opencv-python` and `opencv-python-headless` in the same environment.

## 3. Define local paths

Use an **absolute path outside the repository** for all input data and outputs.
The following shell variables are examples, not hardcoded code requirements:

```bash
export EXP_ROOT="$HOME/cgmr-experiments"
export INPUT_ROOT="$EXP_ROOT/inputs"
export NBIS_ROOT="$EXP_ROOT/nbis-5.0.0"
mkdir -p "$INPUT_ROOT" "$EXP_ROOT/runs"
```

You may put `EXP_ROOT` on another disk. A fast Linux filesystem is preferable
for many small NBIS files; an E-backed WSL path is also supported.
Do not put experiment roots inside the cloned `cgmr/` folder.
All commands below assume the activated environment and repository directory.

## 4. Install MINDTCT and BOZORTH3 (NBIS 5.0.0)

NBIS is a separate native program, not a pip package. Obtain the official
source from [NIST NBIS](https://www.nist.gov/services-resources/software/nist-biometric-image-software-nbis):

```bash
curl --fail --location \
  https://nigos.nist.gov/nist/nbis/nbis_v5_0_0.zip \
  --output "$INPUT_ROOT/nbis_v5_0_0.zip"
sha256sum "$INPUT_ROOT/nbis_v5_0_0.zip"
```

Expected SHA-256:

```text
0adf8ab0f6b0e4208de50ca00ba21d3d77112ecd66288757ddfed21f6bee92c3
```

Build/install with the included source-only helper:

```bash
python -m cgmr.install_nbis \
  --archive "$INPUT_ROOT/nbis_v5_0_0.zip" \
  --build-dir "$EXP_ROOT/nbis-build" \
  --prefix "$NBIS_ROOT"
ls -l "$NBIS_ROOT/bin/mindtct" "$NBIS_ROOT/bin/bozorth3"
cat "$NBIS_ROOT/build_receipt.json"
```

The helper verifies the archive, runs the official setup with
`--without-X11 --without-OPENJP2`, exports all required headers, builds the
libraries, and links only `mindtct` and `bozorth3`. PNG support is retained;
do **not** add `--STDLIBS`, which disables PNG. No matcher source or numerical
settings are modified. Building only the necessary executables avoids unrelated
legacy tools such as `histogen`, whose full-build link can fail on modern GCC.

The detailed log is `"$EXP_ROOT/nbis-build/build.log"`. On failure the command
exits nonzero and identifies this log. Retry with a **new build directory**.
No `sudo` is needed for a user-writable prefix.

An existing installation is also accepted: pass its root with
`--nbis /absolute/path/to/nbis`, containing `bin/mindtct` and `bin/bozorth3`.
The runner hashes both executables in its protocol. Original-run binary hashes
are recorded in `protocol/nbis-reference.json`; recompiling on another system
may change the binary bytes, so check recognition outputs, not just file hashes.

## 5. Obtain FVC2000, FVC2002 and FVC2004

### Corpus used in the paper

Use **DB1, DB2 and DB3**, **Set A and Set B**, from each year; exclude DB4.
Each database has 110 fingers with eight impressions: 880 images per database,
7,920 images total. Set A/B is metadata, **not** this paper's training/test split.
The genuine images are TIFF files named `finger_impression.tif`.

Obtain the data under the publisher's applicable access terms. The exact
publicly hosted research supplement used for this corpus is:

<https://static-content.springer.com/esm/chp%3A10.1007%2F978-3-030-83624-5_4/MediaObjects/74034_3_En_4_MOESM1_ESM.zip>

```bash
curl --fail --location \
  'https://static-content.springer.com/esm/chp%3A10.1007%2F978-3-030-83624-5_4/MediaObjects/74034_3_En_4_MOESM1_ESM.zip' \
  --output "$INPUT_ROOT/fvc.zip"
sha256sum "$INPUT_ROOT/fvc.zip"
python -m cgmr prepare-fvc \
  --archive "$INPUT_ROOT/fvc.zip" \
  --out "$EXP_ROOT/fvc-prepared"
```

Exact archive: **869,928,818 bytes**; SHA-256:

```text
075db0d32b5da7de872eb0714f6a873e04b1cba4f59d0aa678d7196e4611b4e5
```

Legacy MD5: `0412227e3a8c99ab9b0022b8aef9912d`.
The preparation command validates the archive and every selected image hash,
extracts only the required images, regenerates the fixed splits and ordered
pair lists, and writes selection receipts. Do not convert or recompress TIFFs.

### Already downloaded/extracted TIFFs

If you obtained the same image files separately, arrange them as:

```text
/absolute/path/to/fvc/
  FVC2000/
    DB1_A/1_1.tif ... 100_8.tif
    DB1_B/101_1.tif ... 110_8.tif
    DB2_A/ ... DB2_B/ ... DB3_A/ ... DB3_B/
  FVC2002/
    DB1_A/ ... DB1_B/ ... DB2_A/ ... DB2_B/ ... DB3_A/ ... DB3_B/
  FVC2004/
    DB1_A/ ... DB1_B/ ... DB2_A/ ... DB2_B/ ... DB3_A/ ... DB3_B/
```

Then:

```bash
python -m cgmr prepare-fvc \
  --fvc-root /absolute/path/to/fvc \
  --out "$EXP_ROOT/fvc-prepared"
```

This links the external data directory without copying it. Missing files,
different image bytes, incorrect Set B filenames or a different split cohort
cause an explicit error. Use the exact corpus for reproducing the paper.

### Fixed preparation and recognition protocol

The code normalizes grayscale intensity to [0,1] and resolution to 500 ppi
using the published per-database resolutions: FVC2002 DB2 is 569 ppi,
FVC2004 DB3 is 512 ppi; the others are 500 ppi. No test-side crop or automatic
quality exclusion is introduced.

The deterministic identity/hash-group split yields:

| Partition | Fingers | Images | Galleries | Probes | Genuine | Impostor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train (before source filtering) | 381 | 3,048 | - | - | - | - |
| Validation | 134 | 1,072 | 134 | 938 | 938 | 20,580 |
| Internal test, FVC2000/2002 | 145 | 1,160 | 145 | 1,015 | 1,015 | 24,388 |
| External test, FVC2004 | 330 | 2,640 | 330 | 2,310 | 2,310 | 251,790 |

Only impression 1 is gallery; impressions 2-8 are probes. Each probe is matched
against all gallery fingers **in the same database**, not across databases.
Pair files are in `fvc-prepared/pairs/`.

Preparation removes one duplicate training image, leaving 3,047 candidate
sources. Consensus-supported training uses 2,671 sources. The checkpoint-loss
selector uses the fixed 72 validation images with seven degraded variants;
413 cases have consensus support. Confidence selection uses the full validation
recognition population, never either test partition.

## 6. Obtain BID and MNIST for the seven synthetic conditions

These are required for **FVC testing and CGMR retraining**, not for SD302b
recognition.

- **BID**: the full background image archive linked by the FLARE reconstruction:
  <https://drive.google.com/file/d/1Oi88TRcpdjZmJ79WDLb9qFlBNG8q2De6/view>.
  Download locally as `"$INPUT_ROOT/BID.zip"` without repacking.
  The code uses 28,800 `*_in.jpg` background images and excludes masks.
- **MNIST**: training image IDX file only; labels and MNIST test data are not
  needed:

```bash
curl --fail --location \
  https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz \
  --output "$INPUT_ROOT/train-images-idx3-ubyte.gz"
sha256sum "$INPUT_ROOT/BID.zip" "$INPUT_ROOT/train-images-idx3-ubyte.gz"
```

Expected SHA-256:

```text
BID.zip
c54fde9e724f04ddcca78e2f385cb8c576d169df4b2dbf00a5dd3c9fa2cbb449
train-images-idx3-ubyte.gz
440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609
```

Do not unzip BID or decompress the MNIST IDX input for the CLI. Keep both
archives at the supplied paths.

FVC testing covers **1 original + 7 degraded conditions**: original, blur, dry,
wet, background, digits, lines and mixed. The deterministic simulator is an
appendix-based FLARE reconstruction, not the authors' unavailable training
simulator. Native geometry, operation parameters, background ordering, MNIST
sampling, quantization and seed derivation are preserved in
`replication/flare_degradation.py`. Its inputs and seed 20261110 are fixed.

## 7. Reproduce FVC recognition and the consensus ablation

Run all paper methods, including both CGMR models to assess the contribution
of consensus:

```bash
python -m cgmr evaluate-fvc \
  --prepared "$EXP_ROOT/fvc-prepared" \
  --nbis "$NBIS_ROOT" \
  --bid "$INPUT_ROOT/BID.zip" \
  --mnist "$INPUT_ROOT/train-images-idx3-ubyte.gz" \
  --out "$EXP_ROOT/runs/fvc-paper" \
  --workers 4 --device cuda \
  --include-reference
```

`--include-reference` adds **CGMR without consensus**, whose targets are all
original-image MINDTCT detections, alongside **CGMR with consensus**.
Omit this flag for just the main four-method comparison.
Optional `--models /path/to/models` and
`--flare-source /path/to/FLARE_ENH` override default local paths; model hashes
are still checked.

Output layout:

```text
fvc-paper/
  protocol.json
  templates/<split>/gallery/
  templates/<split>/<method>/<condition>/
  evaluation/<split>/<method>/<condition>/
    scores.csv
    extraction.csv
    configuration.json
    completion.json
  analysis/<split>/<condition>/
    common_far.csv
    paired_contrasts.csv
    paired_draws.csv
    <method>_det.csv
  analysis/<split>/condition_means/
    common_far.csv
    paired_contrasts.csv
    configuration.json
```

`<split>` is `test_synthetic` (internal) or `test_external` (FVC2004).
`identity_none` is the original-image condition; the remaining names end
in `_full` (e.g. `background_full`, `mixed_full`). Baseline method IDs are `raw`,
`flare_unetenh` and `flare_priorenh`. The machine-readable identifiers for
**CGMR with consensus** and **CGMR without consensus** are recorded in
`models/manifest.json`, together with their checkpoint files and confidences.

### How the results are calculated

- BOZORTH3 uses `-A minminutiae=10`, with the default remaining settings.
  Templates with fewer than 10 minutiae stay in the attempt denominator as
  rejected comparisons. Extraction/decoder/subprocess errors abort instead.
- Each integer score threshold produces FAR and FRR in each database.
  These rates are averaged with **equal database weight at the same threshold**,
  then the macro DET is interpolated at FAR 0.001 (**0.1%**). It is not the mean
  of separately calibrated database FRRs.
- `common_far.csv` stores FRR as a **fraction**. Multiply by 100 for percentages.
  Aggregate `mean_macro_frr` is also a fraction; CI and paired contrasts have
  explicitly named percentage/percentage-point columns.
- `all_conditions` means **1 original + 7 degraded**; `degraded_only` means
  **7 degraded**. Conditions are averaged equally.
- Bootstrap: 2,000 paired DB-stratified finger draws, seed 481, shared across
  methods and conditions. Genuine pairs have the probe-finger multiplicity;
  impostors use the product of the two finger multiplicities.
  Intervals are conditional on the trained models, not training-seed variation.
- A positive `delta_frr_pp` for rows `a,b` means `a` has a **higher FRR** than
  `b`: `100 * (FRR_a - FRR_b)`. For improvement versus CGMR, read `a=baseline`,
  with-consensus CGMR as `b` (use its identifier from `models/manifest.json`).

Expected main CGMR FRR (%) at FAR 0.1%:

| Condition | Internal FVC2000/2002 | External FVC2004 |
| --- | ---: | ---: |
| Original | 12.86 | 17.58 |
| Blur | 13.99 | 18.33 |
| Dry | 13.86 | 17.10 |
| Wet | 16.36 | 20.71 |
| Background | 31.08 | 35.61 |
| Digits | 13.71 | 18.44 |
| Lines | 16.39 | 19.27 |
| Mixed | 27.69 | 32.96 |
| 1 original + 7 degraded | **18.24** | **22.50** |
| 7 degraded | **19.01** | **23.21** |

For **CGMR without consensus vs CGMR with consensus**, mean FRR (%) is
**19.41 vs 18.24** internally and **24.88 vs 22.50** externally.
The reduction from using consensus (without-consensus FRR minus with-consensus
FRR) is 1.17 pp
[-0.26, 2.52] internally and 2.38 pp [1.37, 3.39] externally.
See `protocol/expected-results.json` for unrounded values and baseline results.

## 8. Obtain SD302b and reproduce frozen plain-to-rolled transfer

Use **NIST SD302b**, not SD302g/h/i, SD27, or latent EBTS files.
Start at the official [NIST SD302 distribution](https://www.nist.gov/itl/iad/image-group/special-database-302).
Download the official baseline image archive as
`"$INPUT_ROOT/sd302b.zip"`. Keep the **original ZIP** intact; it contains image
checksum CSVs required by the runner.

Expected archive size: **4,787,340,509 bytes**. SHA-256:

```text
0e90c09665bd7537594f9d11d726a4ef2d89b311d2ed37fb8c284a9903070fcd
```

The runner reads only these 500 ppi released grayscale PNGs:

| Role | ZIP directory | Initial images |
| --- | --- | ---: |
| Rolled gallery U | `images/baseline/U/500/roll/png/` | 2,000 |
| Plain queries R | `images/baseline/R/500/slap-segmented/png/` | 920 |
| Plain queries S | `images/baseline/S/500/slap-segmented/png/` | 1,080 |

Do not substitute whole slap images, manually resegment, rescale 1,000 ppi
images, or include device V. Single-finger filenames carry participant/device/
finger-position metadata; for example `00002420_R_500_slap_01.png`.

The official confirmed R thumb swap for participant `00002420` changes only
the genuine mapping (finger 1 and 6 exchanged), not the image pixels.
Four unconfirmed S thumb queries for `00002534` and `00002561` are quarantined
before matching. This gives **1,996 queries**, **2,000 U galleries**,
**1,996 genuine** and **3,990,004 impostor** attempts, from 200 participants.
The runner verifies the image checksums and exact cohort counts.

Optional preparation-only check:

```bash
python -m cgmr evaluate-sd302 \
  --sd302-archive "$INPUT_ROOT/sd302b.zip" \
  --nbis "$NBIS_ROOT" \
  --out "$EXP_ROOT/runs/sd302b-paper" \
  --prepare-only
```

Then run all four methods:

```bash
python -m cgmr evaluate-sd302 \
  --sd302-archive "$INPUT_ROOT/sd302b.zip" \
  --nbis "$NBIS_ROOT" \
  --out "$EXP_ROOT/runs/sd302b-paper" \
  --workers 4 --device cuda
```

There is **no SD302b training, fine-tuning, confidence selection or synthetic
degradation**. CGMR with consensus uses the frozen FVC-selected checkpoint and confidence 0.2.
The U gallery is extracted once using raw MINDTCT and shared by all methods.
Each plain query is compared with every U gallery image, including other
fingers of the same participant as impostors.

Outputs:

```text
sd302b-paper/
  preparation/probes.csv
  preparation/gallery.csv
  preparation/exclusions.csv
  preparation/cohort.json
  templates/gallery/
  templates/plain/<method>/
  benchmark/timings.json
  evaluation/plain/<method>/scores.npy
  evaluation/plain/<method>/configuration.json
  analysis/recognition.csv
  analysis/paired_contrasts.csv
  analysis/acquisition_subgroups.csv
  analysis/far_0.0001/plain/<method>_det.csv
  analysis/far_0.0001/plain/<method>_cmc.csv
  analysis/far_0.001/...
```

Rows/columns of each score matrix correspond to `probes.csv`/`gallery.csv`.
Unmatchable attempts have zero stored score and are also rejected through the
matchability mask; they never disappear from denominators.

Recognition uses **pooled** rates, not FVC macro database averaging.
Primary FAR is **0.0001 = 0.01%**; supplementary FAR is **0.001 = 0.1%**.
Rank-1 is identification accuracy (higher is better), not FRR (lower is better).
Ties use pessimistic rank: the genuine must strictly beat every impostor for
rank-1, and zero/invalid genuine scores cannot identify.

Bootstrap uses 2,000 shared participant-cluster query draws with U gallery
fixed, seed 481. R/S results are acquisition-device diagnostics, not dry/wet
labels. Invalid/unattainable bootstrap draws are explicitly counted.

Expected results:

| Probe processing | Rank-1 (%) | FRR @ FAR 0.01% (%) | FRR @ FAR 0.1% (%) |
| --- | ---: | ---: | ---: |
| Raw + MINDTCT | 85.02 | 22.31 | 16.00 |
| UNetEnh + MINDTCT | 85.22 | 24.51 | 17.81 |
| PriorEnh + MINDTCT | 85.22 | 22.09 | 16.99 |
| CGMR with consensus, direct minutiae | **86.07** | **20.41** | **15.64** |

At the primary FAR, Raw-CGMR FRR reduction is 1.90 pp [0.14, 3.62].
The supplementary Raw-CGMR difference is 0.36 pp [-0.82, 1.68].
These are common-BOZORTH3 restoration results, not the near-99% full-FLARE
recognition results reported with its different downstream pipeline.

## 9. Optional: retrain CGMR and reproduce validation selection

Pretrained recognition above is the shortest way to check the paper.
For independent training, use the same FVC preparation and BID/MNIST inputs.
No labels derived from test identities are needed or generated.
The first command trains **CGMR with consensus**; the second trains
**CGMR without consensus**, using all original-image MINDTCT detections
instead of the consensus-filtered pseudo-target set.

```bash
python -m cgmr train-fvc \
  --arm consensus \
  --prepared "$EXP_ROOT/fvc-prepared" \
  --nbis "$NBIS_ROOT" \
  --bid "$INPUT_ROOT/BID.zip" \
  --mnist "$INPUT_ROOT/train-images-idx3-ubyte.gz" \
  --out "$EXP_ROOT/runs/train-consensus" \
  --workers 4

python -m cgmr train-fvc \
  --arm reference \
  --prepared "$EXP_ROOT/fvc-prepared" \
  --nbis "$NBIS_ROOT" \
  --bid "$INPUT_ROOT/BID.zip" \
  --mnist "$INPUT_ROOT/train-images-idx3-ubyte.gz" \
  --out "$EXP_ROOT/runs/train-reference" \
  --workers 4
```

Both models retain the same consensus-based **source eligibility and crop fallback**
for the controlled experiment. The difference is the target set:
cross-impression-confirmed MINDTCT points for **CGMR with consensus**, versus
all original-image MINDTCT points for **CGMR without consensus**.
Using the two models under these matched conditions clarifies the contribution
of consensus filtering, without changing the architecture or matcher.
Both supervise the full valid grid;
only padding is excluded. Non-center cells are Gaussian-weighted
pseudo-negatives, not expert-annotated negatives.

Fixed protocol: widths 80/160/304/608, **10,004,005 parameters**, seed 20261110,
50 epochs, batch 8, **16,700 updates**, AdamW learning rate 0.0002, weight decay
0.0001 and gradient clipping 5. Degradation family/pixels are fixed per source;
deterministic 192x192 crops change by epoch. For the with-consensus model,
target construction uses original-image cross-impression registration and
confirmation by at least two supporting impressions. The without-consensus
model uses all original-image MINDTCT detections as its positive targets.

Each arm selects its own minimum loss checkpoint on the **same 413 supported
validation cases**. Detection confidence is then selected from 0.1 through
0.9 plus 1.0, by mean validation recognition FRR at FAR 0.1%; ties prefer the
higher confidence. No test result selects either setting. The released with-consensus
checkpoint is epoch 36, validation loss 1.1973450861456318, confidence 0.2.

Training outputs `selected.pt`, resumable `last.pt`, per-epoch JSON,
`training_completion.json`, `restoration_validation_support.json`,
`prediction_calibration_curve.csv` and `prediction_calibration.json`.
Only load locally generated resume checkpoints; do not replace `last.pt`
with an untrusted pickle file.

To evaluate a newly trained with-consensus checkpoint without replacing any tracked
model:

```bash
python -m cgmr evaluate-fvc \
  --prepared "$EXP_ROOT/fvc-prepared" \
  --nbis "$NBIS_ROOT" \
  --bid "$INPUT_ROOT/BID.zip" \
  --mnist "$INPUT_ROOT/train-images-idx3-ubyte.gz" \
  --trained-cgmr-root "$EXP_ROOT/runs/train-consensus" \
  --out "$EXP_ROOT/runs/fvc-retrained-consensus" \
  --workers 4 --device cuda
```

For a retrained without-consensus checkpoint (`--arm reference`), use its training root and add
`--include-reference`. The CLI validates the model and its training/validation
selection receipts, then uses its own selected confidence.
This is a newly trained run; retain its actual hash/results rather than
relabelling it as the released checkpoint. The paper's ablation is single-seed.

## 10. Resume, inspect discrepancies, and avoid data publication

After both recognition runs finish, compare their aggregate outputs
automatically:

```bash
python -m cgmr verify-results \
  --fvc-run "$EXP_ROOT/runs/fvc-paper" \
  --sd302-run "$EXP_ROOT/runs/sd302b-paper"
```

Either argument can be supplied alone. This validates completion receipts and
compares FVC per-condition/group means, the available without-consensus minus
with-consensus ablation intervals,
and SD302b FRR/rank-1/FRR intervals. The tolerance is **0.0051 percentage points**
to accommodate the paper tables' two-decimal rounding. A mismatch exits nonzero
with the actual and reference value; it is not silently accepted.

- Rerun an identical command to continue: completed units are verified by
  checksum; template metadata verifies input pixels, settings and model hashes.
  Matching chunks resume independently.
- Changing a model, source file, input, method list or device in the same
  output directory fails explicitly. Use a new output root.
- Keep `protocol.json`, completion receipts and your environment information
  with your results. Reconstructed source/build provenance deliberately has
  different paths from the original workstation, while numerical definitions
  and paper inputs/settings are retained.
- If a result differs, check corpus/hash verification, FVC resolutions,
  matching pair counts, NBIS build receipts, model SHA-256, device/runtime,
  original/degraded condition grouping, and FAR units. Inspect raw per-condition
  outputs before aggregate means. Do not select favorable fingers or retune
  confidence on either test set.
- Use `git status --short` before any publication. The provided ignore rules
  exclude data formats and generated artifacts; only the five explicitly
  allowed pretrained model files are tracked by LFS.
- Share aggregate tables if permitted, **not** fingerprint pixels, minutiae,
  participant metadata or per-pair scores. This repository deliberately omits
  those outputs.

The accompanying validation record describes the checks actually run for this
public export. Frozen original experiment results are the reference;
a fresh 50-epoch retraining is not implied by a successful smoke test.
