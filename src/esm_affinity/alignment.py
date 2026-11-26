"""Alignment between ESMFold2 pair tokens and saved ESMC residue rows."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def crop_tokens_to_esmc_rows(
    interface_protein_token_indices: Sequence[int],
    sequence_length: int,
    interface_protein_residue_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Map cropped protein pair-token indices to ESMC embedding rows.

    ESMC single files exclude BOS/EOS, so embedding row ``r`` represents raw
    sequence residue ``r``. New pair outputs explicitly store residue indices.

    Legacy fallback is intentionally strict. It is valid for this pipeline
    because ESMFold2 receives one unmodified protein before the ligand and its
    standard/UNK protein tokenizer emits one token per residue. Any future
    modified-residue or multi-chain input must provide explicit residue indices.
    """
    token_indices = np.asarray(interface_protein_token_indices, dtype=np.int64)
    if token_indices.ndim != 1:
        raise ValueError("interface protein token indices must be one-dimensional")
    if sequence_length < 0:
        raise ValueError("sequence_length must be non-negative")

    if interface_protein_residue_indices is not None:
        residue_indices = np.asarray(
            interface_protein_residue_indices, dtype=np.int64
        )
        if residue_indices.shape != token_indices.shape:
            raise ValueError(
                "explicit residue indices must have the same shape as token indices"
            )
    else:
        residue_indices = token_indices.copy()

    if residue_indices.size:
        minimum = int(residue_indices.min())
        maximum = int(residue_indices.max())
        if minimum < 0 or maximum >= sequence_length:
            mode = "explicit" if interface_protein_residue_indices is not None else "legacy identity"
            raise ValueError(
                f"{mode} alignment produced residue range [{minimum}, {maximum}] "
                f"for sequence_length={sequence_length}"
            )
    if len(np.unique(token_indices)) != len(token_indices):
        raise ValueError("interface protein token indices contain duplicates")
    return residue_indices
