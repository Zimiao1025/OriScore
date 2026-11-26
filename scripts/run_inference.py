#!/usr/bin/env python3
"""Prepare, extract, and score PL/PP/PN/NL inputs with OriScore."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]

MODALITIES: dict[str, dict[str, Any]] = {
    "PL": {
        "receptor_type": "protein",
        "partner_type": "ligand",
        "max_receptor_tokens": 200,
        "max_partner_tokens": 56,
    },
    "PP": {
        "receptor_type": "protein",
        "partner_type": "protein",
        "max_receptor_tokens": 128,
        "max_partner_tokens": 128,
    },
    "PN": {
        "receptor_type": "protein",
        "partner_type": "rna",
        "max_receptor_tokens": 128,
        "max_partner_tokens": 128,
    },
    "NL": {
        "receptor_type": "rna",
        "partner_type": "ligand",
        "max_receptor_tokens": 128,
        "max_partner_tokens": 56,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=sorted(MODALITIES), required=True)
    parser.add_argument("--input", required=True, help="CSV with uid,receptor,partner.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--uid-column", default="uid")
    parser.add_argument("--receptor-column", default="receptor")
    parser.add_argument("--partner-column", default="partner")
    parser.add_argument("--receptor-type", choices=("protein", "rna", "dna"))
    parser.add_argument("--partner-type", choices=("protein", "rna", "dna", "ligand"))
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_input(args: argparse.Namespace) -> Path:
    path = Path(args.input).resolve()
    frame = pd.read_csv(path, nrows=10)
    required = {args.uid_column, args.receptor_column, args.partner_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return path


def make_config(args: argparse.Namespace, input_path: Path, output_dir: Path) -> dict[str, Any]:
    defaults = MODALITIES[args.modality]
    receptor_type = args.receptor_type or defaults["receptor_type"]
    partner_type = args.partner_type or defaults["partner_type"]
    return {
        "model": {
            "hf_repo": "biohub/ESMFold2",
            "dtype": "bfloat16",
            "compile": False,
        },
        "folding": {
            "num_loops": 10,
            "num_sampling_steps": 200,
            "num_diffusion_samples": args.num_samples,
            "lm_dropout": 0.3,
            "lm_mask_pct": None,
            "msa_max_depth": None,
            "msa_column_mask_rate": 0.1,
            "seed": args.seed,
            "include_embeddings": True,
        },
        "ranking": {"formula": "0.8*iptm+0.2*ptm"},
        "pair_extraction": {
            "source": "auto",
            "interface_cutoff_angstrom": 15.0,
            "crop_polymer_binder_to_interface": True,
            # The locked Stage-1 head consumes only A->B and B->A.  Avoid
            # storing either quadratic self block in the public path.
            "include_binder_self_block": False,
            "include_receptor_self_block": False,
            "save_dtype": "bfloat16",
        },
        "output": {
            "root": str((output_dir / "features").resolve()),
            "skip_existing": True,
        },
        "data": {
            "benchmarks": [
                {
                    "name": args.modality.lower(),
                    "csv": str(input_path),
                    "uid_column": args.uid_column,
                    "receptor_column": args.receptor_column,
                    "binder_column": args.partner_column,
                    "receptor_type": receptor_type,
                    "binder_type": partner_type,
                    "complex_type": args.modality,
                }
            ]
        },
        "runtime": {
            "oom_retry": {
                "enabled": True,
                "fallback_num_loops": 10,
                "fallback_num_sampling_steps": 100,
            }
        },
        "affinity_inference": {
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "max_receptor_tokens": defaults["max_receptor_tokens"],
            "max_partner_tokens": defaults["max_partner_tokens"],
        },
    }


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT, env=env)


def main() -> None:
    args = parse_args()
    if args.features_only and args.score_only:
        raise ValueError("--features-only and --score-only are mutually exclusive")
    if args.gpus <= 0:
        raise ValueError("--gpus must be positive")
    input_path = validate_input(args)
    checkpoint = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = make_config(args, input_path, output_dir)
    config_path = output_dir / "inference.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(
        json.dumps(
            {
                "event": "runtime_config",
                "modality": args.modality,
                "input": str(input_path),
                "checkpoint": str(checkpoint),
                "config": str(config_path),
                "output_dir": str(output_dir),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if args.dry_run:
        run(
            [
                sys.executable,
                str(ROOT / "scripts" / "extract_features.py"),
                "--config",
                str(config_path),
                "--dry-run",
            ]
        )
        return
    if not args.score_only:
        extract = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={args.gpus}",
            str(ROOT / "scripts" / "extract_features.py"),
            "--config",
            str(config_path),
        ]
        run(extract, env=os.environ.copy())
    if args.features_only:
        return
    run(
        [
            sys.executable,
            str(ROOT / "scripts" / "predict_affinity.py"),
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output_dir / "predictions.csv"),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
        ]
    )


if __name__ == "__main__":
    main()
