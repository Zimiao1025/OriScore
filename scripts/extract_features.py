#!/usr/bin/env python3
"""Fold generalized complex benchmarks with one or more ESMFold2 samples.

One model trunk pass is followed by five diffusion samples generated with one
configured seed.  Every candidate CIF and its confidence values are retained.
The AlphaFold-Multimer-style score ``0.8 * ipTM + 0.2 * pTM`` selects the CIF
used for interface cropping and affinity pair-feature export.

The worker is embarrassingly parallel: RANK/WORLD_SIZE deterministically shard
benchmark+UID keys, and LOCAL_RANK selects the visible GPU.  Completion is
marked by a metadata file written after every required output exists, making a
restart safe without distributed collectives.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import gzip
import hashlib
import json
import logging
import os
import re
import signal
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


_REPO = Path(__file__).resolve().parents[1]
_ROOT_SCRIPTS = _REPO / "scripts"
sys.path.insert(0, str(_ROOT_SCRIPTS))

_SAFE_UID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class InputRecord:
    benchmark: str
    uid: str
    receptor: str
    binder: str
    receptor_type: str
    binder_type: str
    complex_type: str
    source_csv: str
    source_rows: list[int] = field(default_factory=list)
    assigned_rank: int | None = None

    @property
    def shard_key(self) -> str:
        return f"{self.benchmark}:{self.uid}"

    @property
    def approximate_tokens(self) -> int:
        receptor = sum(len(x.strip()) for x in self.receptor.split(","))
        if self.binder_type == "ligand":
            # Only a sorting estimate; true ligand tokens are heavy atoms.
            binder = len(self.binder)
        else:
            binder = sum(len(x.strip()) for x in self.binder.split(","))
        return receptor + binder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/inference.yaml",
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        default=None,
        help="Benchmark name to run; repeat for multiple. Default: all.",
    )
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and sharding without importing torch/loading a model.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        return yaml.safe_load(handle)


def _clean_polymer_chains(value: str, *, field_name: str) -> list[str]:
    parts = [part.strip().upper() for part in str(value).split(",")]
    # SAAINT contains valid single/multi-chain values with one trailing comma.
    while parts and not parts[-1]:
        parts.pop()
    if not parts or any(not part for part in parts):
        raise ValueError(f"{field_name} contains an empty internal chain")
    return parts


def _canonical_component(value: str, component_type: str) -> str:
    if component_type == "ligand":
        result = str(value).strip()
        if not result:
            raise ValueError("empty ligand SMILES")
        return result
    return ",".join(_clean_polymer_chains(value, field_name=component_type))


def load_records(
    cfg: dict[str, Any], selected: set[str] | None = None
) -> tuple[list[InputRecord], dict[str, dict[str, int]]]:
    allowed_types = {"protein", "rna", "dna", "ligand"}
    records: list[InputRecord] = []
    summaries: dict[str, dict[str, int]] = {}
    configured = {item["name"] for item in cfg["data"]["benchmarks"]}
    if selected:
        unknown = selected - configured
        if unknown:
            raise ValueError(f"unknown benchmark(s): {sorted(unknown)}")

    for spec in cfg["data"]["benchmarks"]:
        name = str(spec["name"])
        if selected and name not in selected:
            continue
        receptor_type = str(spec["receptor_type"]).lower()
        binder_type = str(spec["binder_type"]).lower()
        if receptor_type not in allowed_types or binder_type not in allowed_types:
            raise ValueError(f"unsupported component types for {name}")
        if receptor_type == "ligand":
            raise ValueError(f"ligand receptor is not supported for {name}")

        path = Path(spec["csv"])
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, mode="rt", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {
                spec["uid_column"],
                spec["receptor_column"],
                spec["binder_column"],
            }
            if spec.get("rank_column") is not None:
                required.add(spec["rank_column"])
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path} is missing columns {sorted(missing)}")
            unique: dict[str, InputRecord] = {}
            n_rows = 0
            for row_index, row in enumerate(reader):
                n_rows += 1
                uid = str(row[spec["uid_column"]]).strip()
                if not uid:
                    raise ValueError(f"empty UID at {path}:{row_index + 2}")
                if not _SAFE_UID.fullmatch(uid):
                    raise ValueError(
                        f"UID {uid!r} at {path}:{row_index + 2} is not filesystem-safe; "
                        "use only letters, digits, '.', '_', and '-'"
                    )
                receptor = _canonical_component(
                    row[spec["receptor_column"]], receptor_type
                )
                binder = _canonical_component(row[spec["binder_column"]], binder_type)
                if uid in unique:
                    previous = unique[uid]
                    if (previous.receptor, previous.binder) != (receptor, binder):
                        raise ValueError(f"UID {uid} maps to inconsistent inputs in {path}")
                    assigned_rank = (
                        int(row[spec["rank_column"]])
                        if spec.get("rank_column") is not None
                        else None
                    )
                    if previous.assigned_rank != assigned_rank:
                        raise ValueError(f"UID {uid} maps to inconsistent ranks in {path}")
                    previous.source_rows.append(row_index)
                    continue
                unique[uid] = InputRecord(
                    benchmark=name,
                    uid=uid,
                    receptor=receptor,
                    binder=binder,
                    receptor_type=receptor_type,
                    binder_type=binder_type,
                    complex_type=str(spec["complex_type"]),
                    source_csv=str(path),
                    source_rows=[row_index],
                    assigned_rank=(
                        int(row[spec["rank_column"]])
                        if spec.get("rank_column") is not None
                        else None
                    ),
                )
        records.extend(unique.values())
        summaries[name] = {
            "input_rows": n_rows,
            "unique_items": len(unique),
            "duplicate_rows": n_rows - len(unique),
        }
    return records, summaries


def shard_for(key: str, world_size: int) -> int:
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % world_size


def item_paths(output_root: Path, record: InputRecord) -> dict[str, Path]:
    item_dir = output_root / record.benchmark / record.uid
    return {
        "dir": item_dir,
        "candidates": item_dir / "candidates",
        "best_cif": item_dir / f"{record.uid}.cif",
        "pair": item_dir / f"{record.uid}.pair.pt",
        "meta": item_dir / f"{record.uid}.meta.json",
        "ranking_json": item_dir / "ranking.json",
        "ranking_csv": item_dir / "ranking.csv",
    }


def item_complete(
    output_root: Path, record: InputRecord, expected_samples: int
) -> bool:
    paths = item_paths(output_root, record)
    required = [
        paths["best_cif"],
        paths["pair"],
        paths["meta"],
        paths["ranking_json"],
        paths["ranking_csv"],
    ]
    if expected_samples > 1:
        required.extend(
            paths["candidates"] / f"sample_{index:03d}.cif"
            for index in range(expected_samples)
        )
    if not all(path.is_file() and path.stat().st_size > 0 for path in required):
        return False
    try:
        meta = json.loads(paths["meta"].read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return bool(
        meta.get("status") == "complete"
        and meta.get("num_diffusion_samples") == expected_samples
    )


def write_input_manifest(
    output_root: Path,
    records: list[InputRecord],
    summaries: dict[str, dict[str, int]],
    world_size: int,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = output_root / "input_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "benchmark",
                "uid",
                "complex_type",
                "receptor_type",
                "binder_type",
                "receptor_chains",
                "binder_chains",
                "approximate_tokens",
                "rank",
                "source_csv",
                "source_rows",
            ],
        )
        writer.writeheader()
        for record in sorted(records, key=lambda x: (x.benchmark, x.uid)):
            receptor_chains = len(record.receptor.split(","))
            binder_chains = (
                1 if record.binder_type == "ligand" else len(record.binder.split(","))
            )
            writer.writerow(
                {
                    "benchmark": record.benchmark,
                    "uid": record.uid,
                    "complex_type": record.complex_type,
                    "receptor_type": record.receptor_type,
                    "binder_type": record.binder_type,
                    "receptor_chains": receptor_chains,
                    "binder_chains": binder_chains,
                    "approximate_tokens": record.approximate_tokens,
                    "rank": (
                        record.assigned_rank
                        if record.assigned_rank is not None
                        else shard_for(record.shard_key, world_size)
                    ),
                    "source_csv": record.source_csv,
                    "source_rows": ",".join(map(str, record.source_rows)),
                }
            )
    (output_root / "input_summary.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "unique_items": len(records),
                "world_size": world_size,
                "benchmarks": summaries,
            },
            indent=2,
            sort_keys=True,
        )
    )


def _component_inputs(value: str, component_type: str, prefix: str) -> list[Any]:
    from esm.models.esmfold2 import DNAInput, LigandInput, ProteinInput, RNAInput

    if component_type == "ligand":
        return [LigandInput(id=f"{prefix}1", smiles=value)]
    classes = {"protein": ProteinInput, "rna": RNAInput, "dna": DNAInput}
    cls = classes[component_type]
    return [
        cls(id=f"{prefix}{index + 1}", sequence=chain)
        for index, chain in enumerate(value.split(","))
    ]


def build_structure_input(record: InputRecord) -> tuple[Any, int, int]:
    from esm.models.esmfold2 import StructurePredictionInput

    receptor = _component_inputs(record.receptor, record.receptor_type, "R")
    binder = _component_inputs(record.binder, record.binder_type, "B")
    return StructurePredictionInput(sequences=[*receptor, *binder]), len(receptor), len(binder)


def _ordered_unique(values: Any) -> list[int]:
    result: list[int] = []
    observed: set[int] = set()
    for value in values.detach().cpu().tolist():
        number = int(value)
        if number not in observed:
            observed.add(number)
            result.append(number)
    return result


def crop_component_pair(
    pair: Any,
    features: dict[str, Any],
    output: dict[str, Any],
    *,
    sample_index: int,
    receptor_chain_count: int,
    binder_is_nonpolymer: bool,
    cutoff: float,
    crop_polymer_binder: bool,
    include_binder_self: bool,
    include_receptor_self: bool,
    save_dtype: Any,
) -> dict[str, Any]:
    import torch

    if pair.ndim == 4:
        pair = pair[0]
    full_shape = tuple(int(x) for x in pair.shape)
    pair = pair.detach().cpu()
    asym_id = features["asym_id"][0].detach().cpu()
    ordered_asym = _ordered_unique(asym_id)
    if not 0 < receptor_chain_count < len(ordered_asym):
        raise ValueError(
            f"invalid receptor chain count {receptor_chain_count} for "
            f"asym IDs {ordered_asym}"
        )
    receptor_asym = ordered_asym[:receptor_chain_count]
    binder_asym = ordered_asym[receptor_chain_count:]
    receptor_mask = torch.zeros_like(asym_id, dtype=torch.bool)
    binder_mask = torch.zeros_like(asym_id, dtype=torch.bool)
    for chain_id in receptor_asym:
        receptor_mask |= asym_id == chain_id
    for chain_id in binder_asym:
        binder_mask |= asym_id == chain_id
    receptor_all = torch.nonzero(receptor_mask, as_tuple=False).squeeze(-1)
    binder_all = torch.nonzero(binder_mask, as_tuple=False).squeeze(-1)
    if not receptor_all.numel() or not binder_all.numel():
        raise ValueError("one component has no ESMFold2 tokens")

    coords = output["sample_atom_coords"][sample_index].detach().cpu().float()
    atom_index = features["distogram_atom_idx"][0].detach().cpu().long()
    token_coords = coords[atom_index]
    distances = torch.cdist(token_coords[receptor_all], token_coords[binder_all])
    receptor_min = distances.min(dim=1).values
    binder_min = distances.min(dim=0).values
    receptor_keep = receptor_all[receptor_min <= cutoff]
    if binder_is_nonpolymer or not crop_polymer_binder:
        binder_keep = binder_all
    else:
        binder_keep = binder_all[binder_min <= cutoff]

    blocks: list[Any] = []
    indices: list[Any] = []

    def add_block(rows: Any, columns: Any) -> None:
        if not rows.numel() or not columns.numel():
            return
        block = pair[rows][:, columns]
        n_rows, n_columns, channels = block.shape
        blocks.append(block.reshape(n_rows * n_columns, channels).to(save_dtype))
        ii = rows[:, None].expand(n_rows, n_columns).reshape(-1)
        jj = columns[None, :].expand(n_rows, n_columns).reshape(-1)
        indices.append(torch.stack([ii, jj], dim=1))

    add_block(receptor_keep, binder_keep)
    add_block(binder_keep, receptor_keep)
    if include_binder_self:
        add_block(binder_keep, binder_keep)
    if include_receptor_self:
        add_block(receptor_keep, receptor_keep)

    if blocks:
        pair_crop = torch.cat(blocks, dim=0)
        pair_indices = torch.cat(indices, dim=0)
    else:
        pair_crop = torch.empty((0, pair.shape[-1]), dtype=save_dtype)
        pair_indices = torch.empty((0, 2), dtype=torch.long)

    receptor_positions = torch.searchsorted(receptor_all, receptor_keep)
    return {
        "pair_crop": pair_crop,
        "pair_indices": pair_indices,
        "full_shape": full_shape,
        "receptor_token_indices": receptor_keep,
        "receptor_residue_indices": receptor_positions,
        "binder_token_indices": binder_keep,
        "receptor_all_token_count": int(receptor_all.numel()),
        "binder_all_token_count": int(binder_all.numel()),
        "receptor_chain_ids": receptor_asym,
        "binder_chain_ids": binder_asym,
    }


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def candidate_confidence(mc: Any, sample_index: int) -> dict[str, Any]:
    import torch

    ptm = _as_float(mc.ptm)
    iptm = _as_float(mc.iptm)
    plddt_mean = float(mc.plddt.detach().float().mean())
    if iptm is not None and ptm is not None:
        score = 0.8 * iptm + 0.2 * ptm
        score_source = "0.8*iptm+0.2*ptm"
    elif iptm is not None:
        score = iptm
        score_source = "iptm_fallback"
    elif ptm is not None:
        score = ptm
        score_source = "ptm_fallback"
    else:
        # Retain a deterministic last-resort order if confidence heads are absent.
        score = plddt_mean
        score_source = "plddt_mean_fallback"
    if not torch.isfinite(torch.tensor(score)):
        raise ValueError(f"non-finite ranking score for sample {sample_index}")
    return {
        "sample_index": sample_index,
        "ranking_score": float(score),
        "ranking_score_source": score_source,
        "iptm": iptm,
        "ptm": ptm,
        "plddt_mean": plddt_mean,
    }


def fold_record(
    model: Any,
    cfg: dict[str, Any],
    record: InputRecord,
    device: str,
) -> dict[str, Any]:
    import torch
    from esm.models.esmfold2 import ESMFold2InputBuilder
    from esm.models.esmfold2.processor import _lm_dropout_context
    from fold_lib import PairCapture

    started = time.perf_counter()
    folding = cfg["folding"]
    pair_cfg = cfg["pair_extraction"]
    seed = int(folding["seed"])
    n_samples = int(folding["num_diffusion_samples"])
    if n_samples < 1:
        raise ValueError("num_diffusion_samples must be at least one")

    # Reset per item so outputs are independent of sharding, ordering, and resume.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    spi, receptor_chain_count, binder_chain_count = build_structure_input(record)
    builder = ESMFold2InputBuilder()
    features: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    capture: Any | None = None
    pair: Any | None = None
    try:
        features, chain_infos = builder.prepare_input(spi, seed=seed, device=device)
        prepared = time.perf_counter()
        capture = PairCapture()
        if pair_cfg["source"] in {"auto", "hook"}:
            capture.register_hooks(model)
        kwargs = {
            "num_loops": int(folding["num_loops"]),
            "num_sampling_steps": int(folding["num_sampling_steps"]),
            "num_diffusion_samples": n_samples,
            "msa_max_depth": folding.get("msa_max_depth"),
            "msa_column_mask_rate": folding.get("msa_column_mask_rate", 0.1),
            "msa_subsample_at_inference": folding.get("msa_max_depth") is not None,
        }
        if folding.get("lm_mask_pct") is not None:
            kwargs["lm_mask_pct"] = folding["lm_mask_pct"]
        embedding_kwarg = capture.find_kwarg(model)
        if pair_cfg["source"] in {"auto", "forward_output"} and embedding_kwarg:
            kwargs[embedding_kwarg] = True

        model_dtype = next(
            (p.dtype for p in model.parameters() if p.is_floating_point()),
            torch.float32,
        )
        with torch.no_grad(), _lm_dropout_context(model, folding.get("lm_dropout")):
            if model_dtype in {torch.bfloat16, torch.float16}:
                with torch.autocast(device_type="cuda", dtype=model_dtype):
                    output = model(**features, **kwargs)
            else:
                output = model(**features, **kwargs)
        capture.remove_hooks()
        forwarded = time.perf_counter()

        pair = capture.extract_from_output(output)
        if pair is None:
            pair = capture.last_hook_pair()
        if pair is None:
            raise RuntimeError("ESMFold2 did not expose a pair representation")

        decoded = builder.decode(
            output,
            features,
            chain_infos,
            num_diffusion_samples=n_samples,
            complex_id=record.uid,
        )
        complexes = decoded if isinstance(decoded, list) else [decoded]
        if len(complexes) != n_samples:
            raise ValueError(f"decoded {len(complexes)} structures, expected {n_samples}")
        candidates: list[dict[str, Any]] = []
        candidate_cifs: list[str] = []
        for index, mc in enumerate(complexes):
            candidates.append(candidate_confidence(mc, index))
            candidate_cifs.append(mc.complex.to_mmcif())
        best_index = max(
            range(n_samples), key=lambda index: candidates[index]["ranking_score"]
        )
        ranked = sorted(
            candidates, key=lambda item: item["ranking_score"], reverse=True
        )
        for rank, item in enumerate(ranked, start=1):
            item["rank"] = rank
            item["selected"] = item["sample_index"] == best_index

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        crop = crop_component_pair(
            pair,
            features,
            output,
            sample_index=best_index,
            receptor_chain_count=receptor_chain_count,
            binder_is_nonpolymer=record.binder_type == "ligand",
            cutoff=float(pair_cfg["interface_cutoff_angstrom"]),
            crop_polymer_binder=bool(
                pair_cfg.get("crop_polymer_binder_to_interface", True)
            ),
            include_binder_self=bool(pair_cfg["include_binder_self_block"]),
            include_receptor_self=bool(pair_cfg["include_receptor_self_block"]),
            save_dtype=dtype_map[pair_cfg["save_dtype"]],
        )
        cropped = time.perf_counter()
        return {
            "candidate_cifs": candidate_cifs,
            "candidates": candidates,
            "ranked_candidates": ranked,
            "best_index": best_index,
            "best_cif": candidate_cifs[best_index],
            "crop": crop,
            "receptor_chain_count": receptor_chain_count,
            "binder_chain_count": binder_chain_count,
            "timings": {
                "prepare_s": prepared - started,
                "forward_s": forwarded - prepared,
                "decode_crop_s": cropped - forwarded,
                "total_s": cropped - started,
            },
        }
    finally:
        if capture is not None:
            capture.remove_hooks()
            capture._captured.clear()
        del pair, output, features, capture
        torch.cuda.empty_cache()
        gc.collect()


def save_fold_result(
    output_root: Path,
    cfg: dict[str, Any],
    record: InputRecord,
    result: dict[str, Any],
) -> None:
    import torch

    paths = item_paths(output_root, record)
    # A single-sample run does not create the candidates/ directory below, so
    # ensure the per-item parent exists before writing the selected CIF and
    # the remaining artifacts.
    paths["dir"].mkdir(parents=True, exist_ok=True)
    multiple_candidates = len(result["candidate_cifs"]) > 1
    if multiple_candidates:
        paths["candidates"].mkdir(parents=True, exist_ok=True)
        for index, cif_text in enumerate(result["candidate_cifs"]):
            (paths["candidates"] / f"sample_{index:03d}.cif").write_text(cif_text)
    paths["best_cif"].write_text(result["best_cif"])

    ranking_payload = {
        "format_version": 1,
        "ranking_score_definition": "0.8*iptm+0.2*ptm",
        "seed": int(cfg["folding"]["seed"]),
        "num_loops": int(cfg["folding"]["num_loops"]),
        "num_sampling_steps": int(cfg["folding"]["num_sampling_steps"]),
        "num_diffusion_samples": int(cfg["folding"]["num_diffusion_samples"]),
        "best_sample_index": int(result["best_index"]),
        "candidates": result["ranked_candidates"],
    }
    paths["ranking_json"].write_text(
        json.dumps(ranking_payload, indent=2, sort_keys=True)
    )
    with paths["ranking_csv"].open("w", newline="") as handle:
        fields = [
            "rank",
            "sample_index",
            "selected",
            "ranking_score",
            "ranking_score_source",
            "iptm",
            "ptm",
            "plddt_mean",
            "cif_path",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in result["ranked_candidates"]:
            row = dict(item)
            row["cif_path"] = (
                f"candidates/sample_{item['sample_index']:03d}.cif"
                if multiple_candidates
                else f"{record.uid}.cif"
            )
            writer.writerow(row)

    crop = result["crop"]
    pair_payload = {
        "pair_crop": crop["pair_crop"],
        "pair_indices": crop["pair_indices"],
        "full_shape": crop["full_shape"],
        # Legacy affinity names retained for loader compatibility.
        "n_protein_tokens": int(crop["receptor_token_indices"].numel()),
        "n_ligand_tokens": int(crop["binder_token_indices"].numel()),
        "protein_chain_id": int(crop["receptor_chain_ids"][0]),
        "ligand_chain_id": int(crop["binder_chain_ids"][0]),
        "interface_protein_token_indices": crop["receptor_token_indices"],
        "interface_protein_residue_indices": crop["receptor_residue_indices"],
        "ligand_token_indices": crop["binder_token_indices"],
        # Explicit generalized names for PP/PN/NL consumers.
        "interface_receptor_token_indices": crop["receptor_token_indices"],
        "interface_receptor_residue_indices": crop["receptor_residue_indices"],
        "interface_binder_token_indices": crop["binder_token_indices"],
        "receptor_chain_ids": torch.tensor(crop["receptor_chain_ids"], dtype=torch.long),
        "binder_chain_ids": torch.tensor(crop["binder_chain_ids"], dtype=torch.long),
        "selected_sample_index": int(result["best_index"]),
        "ranking_score": float(
            result["candidates"][result["best_index"]]["ranking_score"]
        ),
    }
    torch.save(pair_payload, paths["pair"])

    best = result["candidates"][result["best_index"]]
    meta = {
        "format_version": 1,
        "status": "complete",
        "benchmark": record.benchmark,
        "item_id": record.uid,
        "source_id": record.uid,
        "source_csv": record.source_csv,
        "source_rows": record.source_rows,
        "complex_type": record.complex_type,
        "receptor_type": record.receptor_type,
        "binder_type": record.binder_type,
        "receptor_chain_count": result["receptor_chain_count"],
        "binder_chain_count": result["binder_chain_count"],
        "model_repo": cfg["model"]["hf_repo"],
        "seed": int(cfg["folding"]["seed"]),
        "num_loops": int(cfg["folding"]["num_loops"]),
        "num_sampling_steps": int(cfg["folding"]["num_sampling_steps"]),
        "num_diffusion_samples": int(cfg["folding"]["num_diffusion_samples"]),
        "interface_cutoff_angstrom": float(
            cfg["pair_extraction"]["interface_cutoff_angstrom"]
        ),
        "ranking_score_definition": "0.8*iptm+0.2*ptm",
        "best_sample_index": int(result["best_index"]),
        "ranking_score": best["ranking_score"],
        "iptm": best["iptm"],
        "ptm": best["ptm"],
        "plddt_mean": best["plddt_mean"],
        "pair_full_shape": crop["full_shape"],
        "pair_kept_pairs": int(crop["pair_crop"].shape[0]),
        "n_receptor_tokens_total": crop["receptor_all_token_count"],
        "n_binder_tokens_total": crop["binder_all_token_count"],
        "n_protein_tokens": int(crop["receptor_token_indices"].numel()),
        "n_ligand_tokens": int(crop["binder_token_indices"].numel()),
        "interface_protein_token_indices": crop["receptor_token_indices"].tolist(),
        "interface_protein_residue_indices": crop["receptor_residue_indices"].tolist(),
        "ligand_token_indices": crop["binder_token_indices"].tolist(),
        "interface_receptor_token_indices": crop["receptor_token_indices"].tolist(),
        "interface_receptor_residue_indices": crop["receptor_residue_indices"].tolist(),
        "interface_binder_token_indices": crop["binder_token_indices"].tolist(),
        "receptor_chain_ids": crop["receptor_chain_ids"],
        "binder_chain_ids": crop["binder_chain_ids"],
        "timings": result["timings"],
    }
    # Completion marker is deliberately written last.
    paths["meta"].write_text(json.dumps(meta, indent=2, sort_keys=True))


def configure_logging(output_root: Path, rank: int) -> logging.Logger:
    log_dir = output_root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"rank{rank:02d}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(path, mode="a"), logging.StreamHandler(sys.stdout)],
        force=True,
    )
    return logging.getLogger(f"cofolding-rank{rank}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    required_sections = {"data", "model", "folding", "pair_extraction", "output"}
    missing_sections = sorted(required_sections.difference(cfg))
    if missing_sections:
        raise ValueError(
            f"{args.config} is not an ESMFold2 feature-extraction config; "
            f"missing top-level sections: {missing_sections}"
        )
    if args.output_root:
        cfg["output"]["root"] = args.output_root
    output_root = Path(cfg["output"]["root"])
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank {rank} is outside [0, {world_size})")
    selected = set(args.benchmark) if args.benchmark else None
    records, summaries = load_records(cfg, selected)
    assigned_world_size = cfg.get("data", {}).get("preassigned_world_size")
    if assigned_world_size is not None and int(assigned_world_size) != world_size:
        raise ValueError(
            f"config was preassigned for world_size={assigned_world_size}, "
            f"but launcher supplied WORLD_SIZE={world_size}"
        )
    for record in records:
        if record.assigned_rank is not None and not 0 <= record.assigned_rank < world_size:
            raise ValueError(
                f"{record.shard_key} has assigned rank {record.assigned_rank}, "
                f"outside [0, {world_size})"
            )
    if rank == 0:
        write_input_manifest(output_root, records, summaries, world_size)
    shard = [
        record
        for record in records
        if (
            record.assigned_rank
            if record.assigned_rank is not None
            else shard_for(record.shard_key, world_size)
        )
        == rank
    ]
    shard.sort(key=lambda item: (item.approximate_tokens, item.benchmark, item.uid))
    if args.limit is not None:
        shard = shard[: args.limit]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "event": "dry_run",
                    "rank": rank,
                    "world_size": world_size,
                    "total_unique_items": len(records),
                    "rank_items": len(shard),
                    "benchmarks": summaries,
                    "first_items": [r.shard_key for r in shard[:5]],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    import torch
    from fold_lib import load_model

    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    logger = configure_logging(output_root, rank)
    expected_samples = int(cfg["folding"]["num_diffusion_samples"])
    if cfg["output"].get("skip_existing", True):
        pending = [
            record
            for record in shard
            if not item_complete(output_root, record, expected_samples)
        ]
    else:
        pending = shard
    logger.info(
        "rank=%d/%d local_rank=%d device=%s total=%d shard=%d pending=%d",
        rank,
        world_size,
        local_rank,
        device,
        len(records),
        len(shard),
        len(pending),
    )
    if not pending:
        logger.info("Nothing to do")
        return
    model = load_model(cfg, device=device)
    logger.info("Loaded %s", cfg["model"]["hf_repo"])

    stop = {"requested": False}

    def request_stop(signum: int, _frame: Any) -> None:
        logger.warning("received signal %d; stopping after current item", signum)
        stop["requested"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    completed = failed = oom_failed = 0
    began = time.perf_counter()
    failure_path = output_root / "_logs" / f"failures_rank{rank:02d}.jsonl"
    for index, record in enumerate(pending, start=1):
        if stop["requested"]:
            break
        try:
            result = fold_record(model, cfg, record, device)
            save_fold_result(output_root, cfg, record, result)
            completed += 1
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            gc.collect()
            retry_cfg = copy.deepcopy(cfg)
            retry = cfg["runtime"].get("oom_retry", {})
            if retry.get("enabled", False):
                retry_cfg["folding"]["num_loops"] = int(
                    retry["fallback_num_loops"]
                )
                retry_cfg["folding"]["num_sampling_steps"] = int(
                    retry["fallback_num_sampling_steps"]
                )
                try:
                    result = fold_record(model, retry_cfg, record, device)
                    save_fold_result(output_root, retry_cfg, record, result)
                    completed += 1
                    logger.warning("OOM retry succeeded for %s", record.shard_key)
                    continue
                except Exception as retry_error:
                    error = retry_error
            oom_failed += 1
            payload = {
                "benchmark": record.benchmark,
                "uid": record.uid,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            with failure_path.open("a") as handle:
                handle.write(json.dumps(payload) + "\n")
            logger.error("OOM failed %s: %s", record.shard_key, error)
        except Exception as error:
            failed += 1
            payload = {
                "benchmark": record.benchmark,
                "uid": record.uid,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            with failure_path.open("a") as handle:
                handle.write(json.dumps(payload) + "\n")
            logger.error("failed %s: %s", record.shard_key, error)
        if index % args.log_every == 0 or index == len(pending):
            elapsed = time.perf_counter() - began
            rate = index / max(elapsed, 1e-9)
            eta_hours = (len(pending) - index) / max(rate, 1e-9) / 3600
            logger.info(
                "[%d/%d] complete=%d failed=%d oom=%d rate=%.3f/s ETA=%.2fh",
                index,
                len(pending),
                completed,
                failed,
                oom_failed,
                rate,
                eta_hours,
            )
    logger.info(
        "DONE complete=%d failed=%d oom_failed=%d elapsed=%.2fh",
        completed,
        failed,
        oom_failed,
        (time.perf_counter() - began) / 3600,
    )
    if failed or oom_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
