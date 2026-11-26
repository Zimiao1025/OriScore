#!/usr/bin/env python3
"""Score cached ESMFold2 interface features with OriScore Stage 1.

This public inference path intentionally supports the locked Stage-1 donor
(`interface_cross_symmetric_v2`, step 7500).  The donor consumes only the two
directed cross-interface pair blocks, so zero single-token placeholders are
exact and the same checkpoint can be applied to PL, PP, PN, and NL inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from esm_affinity.data import collate_affinity  # noqa: E402
from esm_affinity.model import build_affinity_model  # noqa: E402
from extract_features import InputRecord, item_paths, load_records  # noqa: E402


LOCKED_ARCHITECTURE = "interface_cross_symmetric_v2"
LOCKED_STEP = 7500


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Runtime inference YAML.")
    parser.add_argument("--checkpoint", required=True, help="Stage-1 step-7500 checkpoint.")
    parser.add_argument("--output", required=True, help="Output predictions CSV.")
    parser.add_argument("--weights", choices=("ema", "model"), default="ema")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-nonlocked-checkpoint", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate checkpoint/config/feature coverage without running CUDA inference.",
    )
    return parser.parse_args()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_model_config(state: dict[str, Any]) -> dict[str, Any]:
    try:
        model_cfg = state["config"]["model"]
    except (KeyError, TypeError) as error:
        raise RuntimeError("checkpoint has no config.model section") from error
    if not isinstance(model_cfg, dict):
        raise RuntimeError("checkpoint config.model is not a mapping")
    return model_cfg


def apply_weights(
    model: torch.nn.Module, state: dict[str, Any], weights: str
) -> None:
    model.load_state_dict(state["model"], strict=True)
    if weights == "model":
        return
    shadow = state.get("ema", {}).get("shadow")
    if not isinstance(shadow, dict):
        raise RuntimeError("checkpoint has no EMA shadow; use --weights model")
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if set(shadow) != set(parameters):
        missing = sorted(set(parameters) - set(shadow))[:10]
        extra = sorted(set(shadow) - set(parameters))[:10]
        raise RuntimeError(
            f"EMA parameter mismatch: missing={missing}, extra={extra}"
        )
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(
                shadow[name].to(device=parameter.device, dtype=parameter.dtype)
            )


def dense_pair_item(
    pair: dict[str, Any], meta: dict[str, Any], single_dim: int
) -> dict[str, Any]:
    receptor_value = pair.get(
        "interface_receptor_token_indices",
        pair.get(
            "interface_protein_token_indices",
            meta.get("interface_receptor_token_indices"),
        ),
    )
    partner_value = pair.get(
        "interface_binder_token_indices",
        pair.get("ligand_token_indices", meta.get("interface_binder_token_indices")),
    )
    if receptor_value is None or partner_value is None:
        raise ValueError("pair file has no receptor/partner crop token indices")

    receptor_tokens = torch.as_tensor(receptor_value, dtype=torch.long).tolist()
    partner_tokens = torch.as_tensor(partner_value, dtype=torch.long).tolist()
    if not receptor_tokens or not partner_tokens:
        raise ValueError("interface crop must contain both molecular entities")
    all_tokens = receptor_tokens + partner_tokens
    if len(set(all_tokens)) != len(all_tokens):
        raise ValueError("crop token indices overlap or contain duplicates")

    token_to_local = {token: index for index, token in enumerate(all_tokens)}
    indices = torch.as_tensor(pair["pair_indices"], dtype=torch.long)
    values = torch.as_tensor(pair["pair_crop"]).float()
    if indices.ndim != 2 or indices.shape[1] != 2:
        raise ValueError(f"pair_indices has invalid shape {tuple(indices.shape)}")
    if values.ndim != 2 or len(values) != len(indices):
        raise ValueError("pair_crop/pair_indices shapes are inconsistent")
    try:
        local_i = torch.tensor(
            [token_to_local[int(value)] for value in indices[:, 0]],
            dtype=torch.long,
        )
        local_j = torch.tensor(
            [token_to_local[int(value)] for value in indices[:, 1]],
            dtype=torch.long,
        )
    except KeyError as error:
        raise ValueError(f"sparse pair references a token outside the crop: {error}") from error

    n_nodes = len(all_tokens)
    dense = torch.zeros(n_nodes, n_nodes, values.shape[-1], dtype=torch.float32)
    observed = torch.zeros(n_nodes, n_nodes, dtype=torch.bool)
    if bool(observed[local_i, local_j].any()):
        raise ValueError("pair file contains duplicate sparse indices")
    dense[local_i, local_j] = values
    observed[local_i, local_j] = True

    n_receptor = len(receptor_tokens)
    n_partner = len(partner_tokens)
    cross_expected = 2 * n_receptor * n_partner
    cross_mask = torch.zeros_like(observed)
    cross_mask[:n_receptor, n_receptor:] = True
    cross_mask[n_receptor:, :n_receptor] = True
    if int((observed & cross_mask).sum()) != cross_expected:
        raise ValueError(
            "incomplete directed interface blocks: "
            f"observed={int((observed & cross_mask).sum())}, expected={cross_expected}"
        )

    # The historical general-purpose collator validates a complete B-B block
    # because later affinity heads may pool it.  The locked Stage-1 scorer is
    # strictly cross-only, so public feature files intentionally do not store
    # B-B.  Materialize a zero-valued virtual block solely to satisfy that
    # legacy batching contract; InterfaceCrossSymmetricV2 masks it out before
    # every update and readout.
    observed[n_receptor:, n_receptor:] = True

    return {
        "saved_pair": dense,
        "observed_pair_mask": observed,
        "protein_single": torch.zeros(n_receptor, single_dim),
        "binder_single": torch.zeros(n_partner, single_dim),
        "binder_single_mask": torch.zeros(n_partner, dtype=torch.bool),
        "protein_mask": torch.cat(
            [
                torch.ones(n_receptor, dtype=torch.bool),
                torch.zeros(n_partner, dtype=torch.bool),
            ]
        ),
        "node_token_index": torch.tensor(all_tokens, dtype=torch.long),
        "protein_tokens_before_crop": n_receptor,
        "ligand_tokens_before_crop": n_partner,
    }


@dataclass(frozen=True)
class PublicRecord:
    item: InputRecord


class PublicFeatureDataset(Dataset):
    def __init__(
        self,
        records: list[InputRecord],
        feature_root: Path,
        single_dim: int,
    ) -> None:
        self.records = records
        self.feature_root = feature_root
        self.single_dim = single_dim

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        paths = item_paths(self.feature_root, record)
        pair = torch.load(paths["pair"], map_location="cpu", weights_only=True)
        meta = json.loads(paths["meta"].read_text())
        if meta.get("status") != "complete":
            raise RuntimeError(f"feature metadata is incomplete for {record.uid}")
        item = dense_pair_item(pair, meta, self.single_dim)
        group = f"inference_{record.uid}"
        item.update(
            {
                "label": float("nan"),
                "task": "regression",
                "group_id": group,
                "loss_group_id": group,
                "protein_id": group,
                "source_id": record.uid,
                "content_id": record.uid,
                "modality": record.complex_type.lower(),
                "source": "public_inference",
                "prediction_shift": 0.0,
                "seen_protein": False,
                "assay_label_iqr": float("nan"),
                "relative_supervision_eligible": False,
                "ranking_score": float(
                    pair.get("ranking_score", meta.get("ranking_score", float("nan")))
                ),
                "ptm": float(meta.get("best_ptm", meta.get("ptm", float("nan")))),
                "iptm": float(meta.get("best_iptm", meta.get("iptm", float("nan")))),
            }
        )
        return item


def collate_public(
    items: list[dict[str, Any]], max_receptor_tokens: int, max_partner_tokens: int
) -> dict[str, Any]:
    batch = collate_affinity(
        items,
        max_protein_tokens=max_receptor_tokens,
        max_ligand_tokens=max_partner_tokens,
    )
    for key in ("ranking_score", "ptm", "iptm"):
        batch[key] = [item[key] for item in items]
    return batch


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def feature_coverage(
    records: list[InputRecord], root: Path
) -> tuple[list[InputRecord], list[dict[str, str]]]:
    present: list[InputRecord] = []
    missing: list[dict[str, str]] = []
    for record in records:
        paths = item_paths(root, record)
        reason = None
        if not paths["pair"].is_file():
            reason = "missing_pair"
        elif not paths["meta"].is_file():
            reason = "missing_metadata"
        else:
            try:
                if json.loads(paths["meta"].read_text()).get("status") != "complete":
                    reason = "metadata_not_complete"
            except (OSError, json.JSONDecodeError):
                reason = "invalid_metadata"
        if reason is None:
            present.append(record)
        else:
            missing.append(
                {"benchmark": record.benchmark, "uid": record.uid, "reason": reason}
            )
    return present, missing


@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    model.eval()
    for batch in tqdm(loader, desc="OriScore", unit="batch", dynamic_ncols=True):
        gpu_batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(gpu_batch)
        regression = output["regression"].float().cpu().numpy()
        logits = output["classification_logit"].float().cpu().numpy()
        probability = torch.sigmoid(
            output["classification_logit"].float()
        ).cpu().numpy()
        for index, uid in enumerate(batch["content_id"]):
            rows.append(
                {
                    "uid": uid,
                    "oriscore_regression_score": float(regression[index]),
                    "oriscore_binding_logit": float(logits[index]),
                    "oriscore_binding_probability": float(probability[index]),
                    "structure_ranking_score": float(batch["ranking_score"][index]),
                    "structure_ptm": float(batch["ptm"][index]),
                    "structure_iptm": float(batch["iptm"][index]),
                    "receptor_tokens": int(
                        batch["protein_tokens_after_crop"][index]
                    ),
                    "partner_tokens": int(
                        batch["ligand_tokens_after_crop"][index]
                    ),
                }
            )
    return pd.DataFrame.from_records(rows)


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text())
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_cfg = checkpoint_model_config(state)
    architecture = str(model_cfg.get("architecture"))
    step = int(state.get("global_step", -1))
    if not args.allow_nonlocked_checkpoint and (
        architecture != LOCKED_ARCHITECTURE or step != LOCKED_STEP
    ):
        raise RuntimeError(
            "public release is locked to architecture="
            f"{LOCKED_ARCHITECTURE}, step={LOCKED_STEP}; got "
            f"architecture={architecture}, step={step}"
        )
    if bool(model_cfg.get("entity_context_enabled", False)):
        raise RuntimeError("the public Stage-1 checkpoint must have entity context disabled")

    records, input_summary = load_records(cfg)
    feature_root = Path(cfg["output"]["root"]).resolve()
    records, missing = feature_coverage(records, feature_root)
    coverage = {
        "configured": sum(item["unique_items"] for item in input_summary.values()),
        "present": len(records),
        "missing": len(missing),
        "missing_examples": missing[:20],
    }
    print(json.dumps({"event": "feature_coverage", **coverage}, sort_keys=True))
    if missing:
        raise RuntimeError(
            f"{len(missing)} inputs have no complete features; rerun feature extraction"
        )
    if args.validate_only:
        print(
            json.dumps(
                {
                    "event": "validation_complete",
                    "architecture": architecture,
                    "checkpoint_step": step,
                    "checkpoint_sha256": checkpoint_sha256(checkpoint),
                    "cases": len(records),
                },
                sort_keys=True,
            )
        )
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for OriScore inference")

    inference_cfg = cfg["affinity_inference"]
    batch_size = int(args.batch_size or inference_cfg["batch_size"])
    num_workers = int(
        args.num_workers
        if args.num_workers is not None
        else inference_cfg["num_workers"]
    )
    dataset = PublicFeatureDataset(
        records, feature_root, int(model_cfg.get("single_dim", 2560))
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=lambda items: collate_public(
            items,
            int(inference_cfg["max_receptor_tokens"]),
            int(inference_cfg["max_partner_tokens"]),
        ),
    )
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_affinity_model(model_cfg).to(device)
    apply_weights(model, state, args.weights)
    del state
    frame = predict(model, loader, device)
    atomic_csv(frame, output)
    metadata = {
        "format_version": 1,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
        "checkpoint_step": step,
        "architecture": architecture,
        "weights": args.weights,
        "cases": len(frame),
        "output": str(output),
        "regression_score_semantics": (
            "ranking-oriented Stage-1 score; not calibrated absolute pAffinity"
        ),
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps({"event": "prediction_complete", **metadata}, sort_keys=True))


if __name__ == "__main__":
    main()
