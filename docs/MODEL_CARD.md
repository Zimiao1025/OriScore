# OriScore Stage-1 model card

## Intended use

The public inference path exposes the locked PL Stage-1 interaction donor at
step 7500.  It provides:

- a continuous, ranking-oriented regression score;
- a binary binding logit and sigmoid probability;
- ESMFold2 pTM, ipTM, and the structure-ranking score used to select the
  candidate complex.

The same frozen head can be evaluated zero-shot on PL, PP, PN, and NL inputs.

## Important limitations

- The regression score is trained primarily with assay-centered and ranking
  supervision.  It is **not** a calibrated absolute pKd without an additional
  calibration stage.
- PP, PN, and NL predictions from this checkpoint are zero-shot transfer
  predictions, not modality-specific fine-tuned results.
- Results depend on ESMFold2 structure and interface quality.
- The model is intended for research prioritization, not clinical use.
- Classification probabilities may require calibration for a new data source.

## Reproducibility contract

The scoring script rejects a non-step-7500 or non-`interface_cross_symmetric_v2`
checkpoint unless `--allow-nonlocked-checkpoint` is supplied explicitly.
Predictions record the checkpoint SHA256 and whether EMA or raw model weights
were used.
