"""Stable identifiers shared by manifest and embedding pipelines."""

from __future__ import annotations

import hashlib


def sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()


def protein_id(sequence: str) -> str:
    """Return the 16-hex filesystem ID, with full SHA stored in metadata."""
    return sequence_sha256(sequence)[:16]
