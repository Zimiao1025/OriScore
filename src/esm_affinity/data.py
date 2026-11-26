"""Affinity dataset, sparse-to-dense crop assembly, and batch collation."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .alignment import crop_tokens_to_esmc_rows


PAIR_ROOTS = {
    "train": Path("outputs/esmfold2_pair"),
    "valid": Path("outputs/valid"),
    "casp16": Path("outputs/casp16"),
    "fep_plus_87": Path("outputs/fep_plus_87"),
    "openfe_846": Path("outputs/openfe_846"),
    "openbind_ev_a71_2a": Path("outputs/openbind_ev_a71_2a"),
    "nesso_pl": Path("outputs/nesso_pl"),
}


# Keep this order stable: modality-conditioned PP heads store the integer ID in
# the batch rather than passing Python strings through DDP.  Non-PP datasets
# receive -1 and are accepted by all models that do not enable those heads.
PP_MODALITY_TO_INDEX = {
    "abag": 0,
    "protein_peptide": 1,
    "tcr_pmhc": 2,
}


def attach_assay_label_iqr(
    frame: pd.DataFrame,
    scale_floor: float,
    group_column: str = "group_id",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach one fixed full-group label IQR to every regression row."""
    if group_column not in frame.columns:
        raise ValueError(f"missing label-IQR group column: {group_column}")
    regression = frame["task"].eq("regression")
    # Classification-only training slices do not have an assay label scale.
    # Keep the column present for the common collator/model path, but do not
    # ask pandas to unstack quantiles from an empty regression frame: recent
    # pandas versions return an empty frame without 0.25/0.75 columns.
    if not bool(regression.any()):
        result = frame.copy()
        result["assay_label_iqr"] = np.nan
        return result, {
            "source": "full_filtered_training_assay",
            "group_column": group_column,
            "n_regression_groups": 0,
            "scale_floor": float(scale_floor),
            "label_iqr_mean": None,
            "label_iqr_median": None,
            "label_iqr_min": None,
            "label_iqr_max": None,
            "groups_below_scale_floor": 0,
            "fraction_below_scale_floor": None,
        }
    regression_frame = frame.loc[regression]
    grouped = regression_frame.groupby(
        ["task", group_column], sort=False, observed=True
    )["label"]
    quantiles = grouped.quantile([0.25, 0.75]).unstack()
    label_iqr = (quantiles[0.75] - quantiles[0.25]).astype(float)
    row_keys = pd.MultiIndex.from_frame(frame[["task", group_column]])
    result = frame.copy()
    result["assay_label_iqr"] = label_iqr.reindex(row_keys).to_numpy()
    regression_scales = result.loc[regression, "assay_label_iqr"]
    if regression_scales.isna().any() or not np.isfinite(regression_scales).all():
        raise ValueError("failed to assign finite label IQRs to regression rows")
    group_scales = label_iqr.to_numpy(dtype=np.float64)
    report = {
        "source": "full_filtered_training_assay",
        "group_column": group_column,
        "n_regression_groups": int(len(group_scales)),
        "scale_floor": float(scale_floor),
        "label_iqr_mean": float(group_scales.mean()),
        "label_iqr_median": float(np.median(group_scales)),
        "label_iqr_min": float(group_scales.min()),
        "label_iqr_max": float(group_scales.max()),
        "groups_below_scale_floor": int((group_scales < scale_floor).sum()),
        "fraction_below_scale_floor": float(
            (group_scales < scale_floor).mean()
        ),
    }
    return result, report


def _as_list(value: Any) -> list[int]:
    if isinstance(value, torch.Tensor):
        return value.to(torch.long).tolist()
    return [int(item) for item in value]


def load_cif_token_coordinates(
    path: str | Path,
    expected_tokens: int,
) -> torch.Tensor:
    """Read ESMFold2 representative-token coordinates from an output CIF.

    ESMFold2 emits polymer residues first (one token per residue, represented
    by CA for protein and P for RNA/DNA) and non-polymer heavy atoms second
    (one token per HETATM row). This is the same token order used by
    ``pair_indices`` and ``node_token_index``.
    A small purpose-built reader is considerably cheaper than constructing a
    complete BioPython/gemmi object for every training case.
    """
    polymer: list[list[float]] = []
    ligand: list[list[float]] = []
    with Path(path).open() as handle:
        for line in handle:
            if not (line.startswith("ATOM ") or line.startswith("HETATM ")):
                continue
            fields = line.split()
            if len(fields) < 18:
                raise ValueError(f"malformed atom_site row in {path}: {line!r}")
            xyz = [float(fields[15]), float(fields[16]), float(fields[17])]
            if fields[0] == "ATOM":
                if fields[2] in {"CA", "P"}:
                    polymer.append(xyz)
            else:
                ligand.append(xyz)
    coordinates = torch.tensor(polymer + ligand, dtype=torch.float32)
    if tuple(coordinates.shape) != (expected_tokens, 3):
        raise ValueError(
            f"CIF representative-token coordinates shape={tuple(coordinates.shape)}, "
            f"expected=({expected_tokens}, 3) for {path} "
            f"(polymer_representatives={len(polymer)}, ligand_atoms={len(ligand)})"
        )
    if not torch.isfinite(coordinates).all():
        raise ValueError(f"CIF contains non-finite representative coordinates: {path}")
    return coordinates


def assemble_crop(
    pair: dict[str, Any],
    meta: dict[str, Any],
    single: dict[str, Any],
    binder_single: dict[str, Any] | None = None,
    token_coordinates: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Assemble saved sparse blocks and cropped ESMC residues in local node order."""
    protein_tokens = _as_list(
        pair.get(
            "interface_protein_token_indices",
            meta["interface_protein_token_indices"],
        )
    )
    ligand_tokens = _as_list(
        pair.get("ligand_token_indices", meta["ligand_token_indices"])
    )
    explicit_residues = pair.get(
        "interface_protein_residue_indices",
        meta.get("interface_protein_residue_indices"),
    )
    if explicit_residues is not None:
        explicit_residues = _as_list(explicit_residues)
    residue_rows = crop_tokens_to_esmc_rows(
        protein_tokens,
        int(single["sequence_length"]),
        explicit_residues,
    )
    single_embedding = single["embedding"][torch.as_tensor(residue_rows)].float()
    binder_single_embedding = torch.zeros(
        len(ligand_tokens), single_embedding.shape[-1], dtype=torch.float32
    )
    binder_single_mask = torch.zeros(len(ligand_tokens), dtype=torch.bool)
    if binder_single is not None:
        receptor_tokens_total = int(meta["n_receptor_tokens_total"])
        binder_rows = torch.as_tensor(ligand_tokens, dtype=torch.long) - (
            receptor_tokens_total
        )
        binder_length = int(binder_single["sequence_length"])
        if bool(((binder_rows < 0) | (binder_rows >= binder_length)).any()):
            raise ValueError(
                "binder interface token cannot be mapped to the binder ESMC "
                f"embedding (receptor_tokens_total={receptor_tokens_total}, "
                f"binder_length={binder_length})"
            )
        binder_single_embedding = binder_single["embedding"][binder_rows].float()
        binder_single_mask.fill_(True)

    local_tokens = protein_tokens + ligand_tokens
    if len(set(local_tokens)) != len(local_tokens):
        raise ValueError("protein and ligand crop token sets overlap or contain duplicates")
    token_to_local = {token: index for index, token in enumerate(local_tokens)}
    indices = pair["pair_indices"].to(torch.long)
    try:
        # Explicitly retain an integer dtype for empty sparse crops.  Without
        # dtype=long, torch.tensor([]) defaults to float and fails later with a
        # misleading indexing error before the non-empty crop validation can
        # report the actual malformed sample.
        local_i = torch.tensor(
            [token_to_local[int(i)] for i in indices[:, 0]], dtype=torch.long
        )
        local_j = torch.tensor(
            [token_to_local[int(j)] for j in indices[:, 1]], dtype=torch.long
        )
    except KeyError as error:
        raise ValueError(f"saved pair references token outside crop: {error}") from error

    n_nodes = len(local_tokens)
    pair_values = pair["pair_crop"].float()
    dense = torch.zeros(n_nodes, n_nodes, pair_values.shape[-1], dtype=torch.float32)
    observed = torch.zeros(n_nodes, n_nodes, dtype=torch.bool)
    if observed[local_i, local_j].any():
        raise ValueError("duplicate pair indices in sparse crop")
    dense[local_i, local_j] = pair_values
    observed[local_i, local_j] = True
    protein_mask = torch.zeros(n_nodes, dtype=torch.bool)
    protein_mask[: len(protein_tokens)] = True

    expected_observed = (
        2 * len(protein_tokens) * len(ligand_tokens) + len(ligand_tokens) ** 2
    )
    if int(observed.sum()) != expected_observed:
        raise ValueError(
            f"observed pair rows={int(observed.sum())}, expected={expected_observed}"
        )
    result = {
        "saved_pair": dense,
        "observed_pair_mask": observed,
        "protein_single": single_embedding,
        "binder_single": binder_single_embedding,
        "binder_single_mask": binder_single_mask,
        "protein_mask": protein_mask,
        "node_token_index": torch.tensor(local_tokens, dtype=torch.long),
    }
    if token_coordinates is not None:
        result["token_coordinates"] = token_coordinates[
            torch.as_tensor(local_tokens, dtype=torch.long)
        ]
    return result


def _top_scoring_indices(scores: torch.Tensor, limit: int) -> torch.Tensor:
    if len(scores) <= limit:
        return torch.arange(len(scores), dtype=torch.long)
    # stable=True makes ties deterministic; sorting the selected indices restores
    # original ESMFold2 token order after top-k selection.
    ranked = torch.argsort(scores, descending=True, stable=True)[:limit]
    return ranked.sort().values


def crop_assembled(
    item: dict[str, Any],
    max_protein_tokens: int,
    max_ligand_tokens: int,
) -> dict[str, Any]:
    """Second-stage crop using cross-interface pair-embedding L2 scores."""
    n_protein = int(item["protein_mask"].sum())
    n_nodes = item["saved_pair"].shape[0]
    n_ligand = n_nodes - n_protein
    if n_protein <= 0 or n_ligand <= 0:
        raise ValueError("crop must contain at least one protein and ligand token")

    pair_norm = torch.linalg.vector_norm(item["saved_pair"], dim=-1)
    protein_score = (
        pair_norm[:n_protein, n_protein:].mean(dim=1)
        + pair_norm[n_protein:, :n_protein].mean(dim=0)
    )
    ligand_score = (
        pair_norm[:n_protein, n_protein:].mean(dim=0)
        + pair_norm[n_protein:, :n_protein].mean(dim=1)
    )
    protein_keep = _top_scoring_indices(protein_score, max_protein_tokens)
    ligand_keep_relative = _top_scoring_indices(ligand_score, max_ligand_tokens)
    ligand_keep = ligand_keep_relative + n_protein
    keep = torch.cat([protein_keep, ligand_keep])

    result = dict(item)
    result["saved_pair"] = item["saved_pair"][keep][:, keep]
    result["observed_pair_mask"] = item["observed_pair_mask"][keep][:, keep]
    result["protein_single"] = item["protein_single"][protein_keep]
    result["binder_single"] = item["binder_single"][ligand_keep_relative]
    result["binder_single_mask"] = item["binder_single_mask"][
        ligand_keep_relative
    ]
    result["protein_mask"] = torch.cat(
        [
            torch.ones(len(protein_keep), dtype=torch.bool),
            torch.zeros(len(ligand_keep), dtype=torch.bool),
        ]
    )
    result["node_token_index"] = item["node_token_index"][keep]
    if "token_coordinates" in item:
        result["token_coordinates"] = item["token_coordinates"][keep]
    result["protein_tokens_before_crop"] = n_protein
    result["ligand_tokens_before_crop"] = n_ligand
    result["protein_tokens_after_crop"] = len(protein_keep)
    result["ligand_tokens_after_crop"] = len(ligand_keep)

    expected = (
        2 * len(protein_keep) * len(ligand_keep) + len(ligand_keep) ** 2
    )
    if int(result["observed_pair_mask"].sum()) != expected:
        raise ValueError("second-stage crop broke cross/ligand-self block completeness")
    return result


class AffinityDataset(Dataset):
    def __init__(
        self,
        index_path: str | Path,
        split: str,
        repo_root: str | Path,
        single_cache_size: int = 8,
        include_token_coordinates: bool = False,
        coordinate_cache_size: int = 8,
        pair_root: str | Path | None = None,
        single_root: str | Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        frame = pd.read_csv(
            index_path,
            dtype={
                "source_id": str,
                "group_id": str,
                "binder_protein_id": str,
            },
        )
        self.frame = frame[frame["split"] == split].reset_index(drop=True)
        self.split = split
        self.single_cache_size = single_cache_size
        self.include_token_coordinates = include_token_coordinates
        self.coordinate_cache_size = coordinate_cache_size
        self._single_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._coordinate_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        default_pair_root = PAIR_ROOTS.get(split)
        if pair_root is None and default_pair_root is None:
            raise ValueError(
                f"No default pair root for split={split!r}; configure data.split_pair_roots"
            )
        configured_pair_root = Path(pair_root or default_pair_root)
        configured_single_root = Path(single_root or "outputs/esmc6b_single")
        self.pair_root = (
            configured_pair_root
            if configured_pair_root.is_absolute()
            else self.repo_root / configured_pair_root
        )
        self.single_root = (
            configured_single_root
            if configured_single_root.is_absolute()
            else self.repo_root / configured_single_root
        )

    def __len__(self) -> int:
        return len(self.frame)

    def _load_single(self, protein_id: str) -> dict[str, Any]:
        cached = self._single_cache.pop(protein_id, None)
        if cached is not None:
            self._single_cache[protein_id] = cached
            return cached
        path = self.single_root / protein_id / f"{protein_id}.single.pt"
        item = torch.load(path, map_location="cpu", weights_only=True)
        self._single_cache[protein_id] = item
        while len(self._single_cache) > self.single_cache_size:
            self._single_cache.popitem(last=False)
        return item

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        item_id = str(row.content_id)
        pair_root = self.pair_root / item_id
        pair = torch.load(
            pair_root / f"{item_id}.pair.pt",
            map_location="cpu",
            weights_only=True,
        )
        meta = json.loads((pair_root / f"{item_id}.meta.json").read_text())
        token_coordinates = None
        if self.include_token_coordinates:
            token_coordinates = self._coordinate_cache.pop(item_id, None)
            if token_coordinates is None:
                token_coordinates = load_cif_token_coordinates(
                    pair_root / f"{item_id}.cif",
                    expected_tokens=int(pair["full_shape"][0]),
                )
            self._coordinate_cache[item_id] = token_coordinates
            while len(self._coordinate_cache) > self.coordinate_cache_size:
                self._coordinate_cache.popitem(last=False)
        try:
            binder_protein_id = row.get("binder_protein_id")
            has_binder_single = (
                isinstance(binder_protein_id, str)
                and binder_protein_id
                and binder_protein_id.lower() != "nan"
            )
            assembled = assemble_crop(
                pair,
                meta,
                self._load_single(str(row.protein_id)),
                binder_single=(
                    self._load_single(binder_protein_id)
                    if has_binder_single
                    else None
                ),
                token_coordinates=token_coordinates,
            )
        except Exception as error:
            raise ValueError(
                "failed to assemble affinity sample "
                f"(content_id={item_id!r}, group_id={str(row.group_id)!r}, "
                f"protein_id={str(row.protein_id)!r}): {error}"
            ) from error
        seen_value = row.seen_protein
        seen_protein = (
            str(seen_value).lower() == "true"
            if isinstance(seen_value, str)
            else bool(seen_value)
        )
        assembled.update(
            {
                "label": float(row.label),
                "task": str(row.task),
                "group_id": str(row.group_id),
                "loss_group_id": str(row.get("loss_group_id", row.group_id)),
                "protein_id": str(row.protein_id),
                "source_id": str(row.source_id),
                "content_id": item_id,
                "modality": str(row.get("modality", "unknown")),
                "source": str(row.get("source", "unknown")),
                "source_nuisance_index": int(
                    row.get("source_nuisance_index", -1)
                ),
                "prediction_shift": float(row.prediction_shift),
                "seen_protein": seen_protein,
                "assay_label_iqr": float(
                    row.get("assay_label_iqr", float("nan"))
                ),
                "relative_supervision_eligible": bool(
                    row.get("relative_supervision_eligible", True)
                ),
            }
        )
        return assembled


def collate_affinity(
    items: list[dict[str, Any]],
    max_protein_tokens: int = 200,
    max_ligand_tokens: int = 56,
) -> dict[str, Any]:
    if not items:
        raise ValueError("cannot collate an empty batch")
    if max_protein_tokens <= 0 or max_ligand_tokens <= 0:
        raise ValueError("crop limits must be positive")
    cropped_items = []
    for item in items:
        try:
            cropped_items.append(
                crop_assembled(item, max_protein_tokens, max_ligand_tokens)
            )
        except Exception as error:
            identity = ", ".join(
                f"{key}={item.get(key, '<missing>')!r}"
                for key in ("content_id", "group_id", "protein_id")
            )
            raise ValueError(
                f"failed to crop affinity sample ({identity}): {error}"
            ) from error
    items = cropped_items
    pair_dim = items[0]["saved_pair"].shape[-1]
    single_dim = items[0]["protein_single"].shape[-1]
    max_nodes = max_protein_tokens + max_ligand_tokens
    batch_size = len(items)
    saved_pair = torch.zeros(batch_size, max_nodes, max_nodes, pair_dim)
    observed = torch.zeros(batch_size, max_nodes, max_nodes, dtype=torch.bool)
    pair_mask = torch.zeros(batch_size, max_nodes, max_nodes, dtype=torch.bool)
    protein_single = torch.zeros(batch_size, max_nodes, single_dim)
    single_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    protein_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    node_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    node_token_index = torch.full(
        (batch_size, max_nodes), -1, dtype=torch.long
    )
    has_coordinates = ["token_coordinates" in item for item in items]
    if any(has_coordinates) and not all(has_coordinates):
        raise ValueError("batch mixes samples with and without CIF token coordinates")
    token_coordinates = (
        torch.zeros(batch_size, max_nodes, 3) if all(has_coordinates) else None
    )

    for batch_index, item in enumerate(items):
        n_protein = item["protein_single"].shape[0]
        n_ligand = item["saved_pair"].shape[0] - n_protein
        source = torch.arange(n_protein + n_ligand)
        destination = torch.cat(
            [
                torch.arange(n_protein),
                torch.arange(max_protein_tokens, max_protein_tokens + n_ligand),
            ]
        )
        saved_pair[batch_index][destination[:, None], destination[None, :]] = (
            item["saved_pair"][source[:, None], source[None, :]]
        )
        observed[batch_index][destination[:, None], destination[None, :]] = (
            item["observed_pair_mask"][source[:, None], source[None, :]]
        )
        protein_single[batch_index, :n_protein] = item["protein_single"]
        protein_single[batch_index, destination[n_protein:]] = item[
            "binder_single"
        ]
        single_mask[batch_index, :n_protein] = True
        single_mask[batch_index, destination[n_protein:]] = item[
            "binder_single_mask"
        ]
        protein_mask[batch_index, :n_protein] = True
        node_mask[batch_index, destination] = True
        node_token_index[batch_index, destination] = item["node_token_index"]
        if token_coordinates is not None:
            token_coordinates[batch_index, destination] = item["token_coordinates"]

    pair_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)

    # Task/group is the atomic loss unit. Numeric codes preserve these boundaries
    # after tensors move to the GPU, without making the loss depend on strings.
    group_codes: dict[tuple[str, str], int] = {}
    loss_group_index = []
    for item in items:
        key = (item["task"], item.get("loss_group_id", item["group_id"]))
        if key not in group_codes:
            group_codes[key] = len(group_codes)
        loss_group_index.append(group_codes[key])

    # Source-centered regression is deliberately broader than the atomic
    # target/source loss group above.  It compares examples from different
    # targets that originate from the same dataset/source, matching the
    # source-grouped correlation used by the frozen ScoreBench evaluation.
    # Include task and modality in the key so unrelated heads can never be
    # coupled even when two datasets happen to use the same source label.
    source_group_codes: dict[tuple[str, str, str], int] = {}
    source_group_index = []
    for item in items:
        key = (
            item["task"],
            item.get("modality", "unknown"),
            item.get("source", "unknown"),
        )
        if key not in source_group_codes:
            source_group_codes[key] = len(source_group_codes)
        source_group_index.append(source_group_codes[key])

    result = {
        "saved_pair": saved_pair,
        "observed_pair_mask": observed,
        "pair_mask": pair_mask,
        "protein_single": protein_single,
        "single_mask": single_mask,
        "protein_mask": protein_mask,
        "node_mask": node_mask,
        "node_token_index": node_token_index,
        "protein_tokens_before_crop": torch.tensor(
            [item["protein_tokens_before_crop"] for item in items]
        ),
        "ligand_tokens_before_crop": torch.tensor(
            [item["ligand_tokens_before_crop"] for item in items]
        ),
        "protein_tokens_after_crop": torch.tensor(
            [item["protein_tokens_after_crop"] for item in items]
        ),
        "ligand_tokens_after_crop": torch.tensor(
            [item["ligand_tokens_after_crop"] for item in items]
        ),
        "label": torch.tensor([item["label"] for item in items], dtype=torch.float32),
        "is_regression": torch.tensor(
            [item["task"] == "regression" for item in items], dtype=torch.bool
        ),
        "loss_group_index": torch.tensor(loss_group_index, dtype=torch.long),
        "source_group_index": torch.tensor(
            source_group_index, dtype=torch.long
        ),
        "assay_label_iqr": torch.tensor(
            [item["assay_label_iqr"] for item in items], dtype=torch.float32
        ),
        "relative_supervision_mask": torch.tensor(
            [item.get("relative_supervision_eligible", True) for item in items],
            dtype=torch.bool,
        ),
        "group_id": [item["group_id"] for item in items],
        "loss_group_id": [
            item.get("loss_group_id", item["group_id"]) for item in items
        ],
        "protein_id": [item["protein_id"] for item in items],
        "source_id": [item["source_id"] for item in items],
        "content_id": [item["content_id"] for item in items],
        "modality": [item.get("modality", "unknown") for item in items],
        "modality_index": torch.tensor(
            [
                PP_MODALITY_TO_INDEX.get(item.get("modality", "unknown"), -1)
                for item in items
            ],
            dtype=torch.long,
        ),
        "source": [item.get("source", "unknown") for item in items],
        "source_nuisance_index": torch.tensor(
            [item.get("source_nuisance_index", -1) for item in items],
            dtype=torch.long,
        ),
        "prediction_shift": torch.tensor(
            [item["prediction_shift"] for item in items], dtype=torch.float32
        ),
        "seen_protein": torch.tensor(
            [item["seen_protein"] for item in items], dtype=torch.bool
        ),
    }
    if token_coordinates is not None:
        result["token_coordinates"] = token_coordinates
    return result
