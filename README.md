# OriScore

OriScore is a transferable affinity-scoring framework for biomolecular
interactions. This repository provides the reproducible inference path for the
locked **PL Stage-1 donor** (`interface_cross_symmetric_v2`, step 7500, seed
329) and applies the same interaction head to four modalities:

- **PL**: protein–ligand;
- **PP**: protein–protein;
- **PN**: protein–nucleic acid;
- **NL**: nucleic acid–ligand.

Starting from raw sequences/SMILES, the pipeline predicts candidate complexes
with ESMFold2, selects the structure with the largest
`0.8 × ipTM + 0.2 × pTM`, extracts the two directed interface pair blocks, and
scores their exchange-symmetric representation with OriScore.

> Model weights are intentionally not committed. See
> [checkpoints/README.md](checkpoints/README.md) for the required filename and
> SHA256 contract.

## Locked model

The public model is the PL Stage-1 checkpoint at step 7500. It uses:

- two `PairUpdateBlock`s over cross-interface cells only;
- separate pooling of A→B and B→A followed by exchange-invariant fusion;
- no receptor or partner self-pair pooling;
- no ESMC single-token entity branch;
- one regression score and one binding-classification logit.

This makes one frozen architecture applicable to PL, PP, PN, and NL. PP/PN/NL
results are **zero-shot transfers** from the PL donor; modality-specific
fine-tuned checkpoints are outside this initial release.

## Installation

The supported setup is Linux, Python 3.12, CUDA, and an NVIDIA GPU with enough
memory for ESMFold2. `mamba` or `micromamba` is required by the helper:

```bash
git clone https://github.com/Zimiao1025/OriScore.git
cd OriScore

bash scripts/setup_env.sh
source .venv/bin/activate
```

The script installs PyTorch from the CUDA 12.8 wheel index by default, the
pinned Biohub ESM source revision, and the matching Biohub Transformers
revision. Override `PYTORCH_INDEX_URL` when your driver/toolchain requires a
different wheel:

```bash
PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 \
  bash scripts/setup_env.sh
```

ESMFold2 weights are loaded from `biohub/ESMFold2`. If the model is gated in
your environment, authenticate with Hugging Face before inference. Offline
clusters may point `HF_HOME` at a pre-populated cache and set
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## Checkpoint

Copy the separately distributed checkpoint to:

```text
checkpoints/oriscore_stage1_step7500.pt
```

Then verify its digest:

```bash
echo "8d42a4aae2685614b500558ffb2a2e9b0fe5d7229ec4557b1911850f0ed41993  checkpoints/oriscore_stage1_step7500.pt" \
  | sha256sum --check
```

Inference defaults to the checkpoint's EMA weights. The scorer rejects a
different architecture or step unless an explicit expert-only override is
used.

## Input

Prepare one CSV with `uid,receptor,partner`. Polymer chains are separated by a
comma and therefore must be CSV-quoted. `uid` may contain only letters,
digits, `.`, `_`, and `-`.

```csv
uid,receptor,partner
case_001,"MKT...,GAA...",CC(=O)Oc1ccccc1C(=O)O
```

See [docs/INPUT_FORMAT.md](docs/INPUT_FORMAT.md) and the four files in
[`examples/`](examples/) for modality-specific examples.

## Inference

The same command performs resumable multi-GPU feature extraction and then
affinity scoring. Set `--gpus 1` for a single GPU.

### Protein–ligand (PL)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python scripts/run_inference.py \
  --modality PL \
  --input examples/pl.csv \
  --checkpoint checkpoints/oriscore_stage1_step7500.pt \
  --output-dir outputs/pl \
  --gpus 8
```

### Protein–protein (PP)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python scripts/run_inference.py \
  --modality PP \
  --input examples/pp.csv \
  --checkpoint checkpoints/oriscore_stage1_step7500.pt \
  --output-dir outputs/pp \
  --gpus 8
```

### Protein–nucleic acid (PN)

The default partner is RNA. Use `--partner-type dna` for protein–DNA.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python scripts/run_inference.py \
  --modality PN \
  --input examples/pn.csv \
  --checkpoint checkpoints/oriscore_stage1_step7500.pt \
  --output-dir outputs/pn \
  --gpus 8
```

### Nucleic acid–ligand (NL)

The default receptor is RNA. Use `--receptor-type dna` for DNA–ligand.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python scripts/run_inference.py \
  --modality NL \
  --input examples/nl.csv \
  --checkpoint checkpoints/oriscore_stage1_step7500.pt \
  --output-dir outputs/nl \
  --gpus 8
```

For a cluster-safe two-stage workflow, feature extraction and scoring can be
separated:

```bash
# GPU workers: structure ensemble + interface features
python scripts/run_inference.py ... --features-only

# Later: reuse complete features without folding again
python scripts/run_inference.py ... --score-only
```

## Outputs

Each output directory contains:

- `features/<modality>/<uid>/<uid>.cif`: selected ESMFold2 structure;
- `features/<modality>/<uid>/ranking.csv`: all structure candidates and scores;
- `features/<modality>/<uid>/<uid>.pair.pt`: sparse directed interface blocks;
- `predictions.csv`: regression score, binding logit/probability, and structure
  confidence values;
- `predictions.metadata.json`: architecture, step, weight source, and checkpoint
  SHA256 used for the run.

The regression value is a **ranking-oriented score**, not a calibrated
absolute pKd. Classification probabilities may also require calibration for a
new data source. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

For compatibility with the historical general-purpose batch collator, the
scorer materializes a zero-valued partner-self placeholder in memory. The
locked cross-only architecture masks it from all pair updates and readout; it
is not stored on disk and cannot affect predictions.

## Validation and dry run

Validate CSV parsing and deterministic sharding without loading a model:

```bash
python scripts/run_inference.py \
  --modality PL \
  --input examples/pl.csv \
  --checkpoint checkpoints/oriscore_stage1_step7500.pt \
  --output-dir outputs/dry_run \
  --gpus 1 \
  --dry-run
```

## Citation

The OriScore manuscript and a formal citation will be added upon release.

## Third-party software

See [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md). Model access remains subject
to the terms of the respective upstream providers.
