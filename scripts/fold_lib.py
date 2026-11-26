"""Core library: HuggingFace-style ESMFold2 folding + interface pair extraction.

Public API:
    load_model(cfg)                     -> model
    fold_one(model, cfg, seq, smiles, item_id) -> FoldResult
    save_result(cfg, result)            -> paths

Design notes
------------
* Uses `transformers.models.esmfold2.modeling_esmfold2.ESMFold2Model` — the
  HuggingFace loading pattern (README:196).
* Uses `esm.models.esmfold2.ESMFold2InputBuilder` for input tensorization,
  because there is no HF `AutoProcessor` for ESMFold2 (AF3-style features
  cannot be produced from a tokenizer).
* Pair embedding retrieval:
    1. First tries `include_embeddings=True` as a forward kwarg — the cloud
       SDK's `FoldingConfig.include_embeddings` (esm/sdk/api.py:410) maps to
       this on the model side.
    2. Falls back to a forward hook on the last `PairUpdateBlock` — used by
       binder_design.py.
* Interface cropping: for each token, use `distogram_atom_idx` (the
  representative atom per token) to derive a token-level coordinate. Compute
  a token-token distance matrix and mask by chain identity + cutoff.
"""

from __future__ import annotations

import gc
import json
import os
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --- Offline-friendly CCD path resolution ---
# `esm.models.esmfold2.conformers.load_ccd` will try to download ccd.pkl from
# HuggingFace unless `ESMCFOLD_CCD_PATH` points to a local copy. Auto-detect
# a pre-downloaded ccd.pkl (repo root or common cache locations) and set the
# env var *before* importing anything from `esm.models.esmfold2`.
def _autoset_ccd_path() -> None:
    if os.environ.get("ESMCFOLD_CCD_PATH"):
        return
    candidates = [
        Path(__file__).resolve().parent.parent / "ccd.pkl",       # repo root
        Path.home() / ".cache" / "esmcfold" / "ccd.pkl",
    ]
    for p in candidates:
        if p.exists():
            os.environ["ESMCFOLD_CCD_PATH"] = str(p)
            return


_autoset_ccd_path()

import torch
import yaml

# ESMFold2 input pipeline (this repo)
from esm.models.esmfold2 import (
    ESMFold2InputBuilder,
    LigandInput,
    ProteinInput,
    StructurePredictionInput,
)


# =============================================================================
# Config
# =============================================================================


def load_config(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


# =============================================================================
# Model loading
# =============================================================================


def load_model(cfg: dict, device: str | torch.device = "cuda") -> torch.nn.Module:
    """Load ESMFold2 from HuggingFace and move to `device`."""
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

    dtype = _DTYPE_MAP[cfg["model"]["dtype"]]
    model = ESMFold2Model.from_pretrained(
        cfg["model"]["hf_repo"], torch_dtype=dtype
    )
    model = model.to(device).eval()

    if cfg["model"].get("compile", False):
        _apply_torch_compile(model)

    return model


def _apply_torch_compile(model: torch.nn.Module) -> None:
    """Compile the hottest blocks. Mirrors binder_design.py:_apply_torch_compile."""
    try:
        from transformers.models.esmfold2.modeling_esmfold2_common import (
            PairUpdateBlock,
        )
        from transformers.models.esmc.modeling_esmc import UnifiedTransformerBlock
    except Exception:
        return

    torch._dynamo.config.cache_size_limit = 512
    torch._dynamo.config.accumulated_cache_size_limit = 512
    targets = (PairUpdateBlock, UnifiedTransformerBlock)

    def _maybe(m: torch.nn.Module) -> None:
        if isinstance(m, targets):
            m.forward = torch.compile(m.forward)  # type: ignore[assignment]

    model.apply(_maybe)


# =============================================================================
# Result container
# =============================================================================


@dataclass
class FoldResult:
    item_id: str
    ok: bool
    # Optional original id from the source table (e.g. query_id). Saved in
    # meta.json but not used for filenames.
    source_id: str | None = None
    cif: str | None = None
    plddt: torch.Tensor | None = None
    ptm: float | None = None
    iptm: float | None = None
    # Minimum cross-entity predicted aligned error.  PAE is directional, so
    # retain both blocks as well as their joint minimum.  Lower is better.
    min_ipae: float | None = None
    min_ipae_protein_to_ligand: float | None = None
    min_ipae_ligand_to_protein: float | None = None
    # Cropped pair tensor + index metadata
    pair_crop: torch.Tensor | None = None       # [K, C_z] where K = kept token pairs
    pair_indices: torch.Tensor | None = None    # [K, 2] token-index pairs (i, j)
    pair_full_shape: tuple[int, int, int] | None = None  # (L, L, C_z) before crop
    n_protein_tokens: int | None = None
    n_ligand_tokens: int | None = None
    protein_chain_id: int | None = None
    ligand_chain_id: int | None = None
    # 0-based token indices of the residues/atoms kept by the interface crop.
    interface_protein_token_indices: list[int] | None = None
    # 0-based raw-sequence residue index corresponding to every interface
    # protein token. Explicitly stored to avoid assuming token==residue for
    # future modified-residue or multi-chain inputs.
    interface_protein_residue_indices: list[int] | None = None
    ligand_token_indices: list[int] | None = None
    error: str | None = None
    timings: dict[str, float] = field(default_factory=dict)


# =============================================================================
# Pair embedding capture
# =============================================================================


class PairCapture:
    """Context manager that grabs the last pair tensor produced by the trunk.

    Strategy
    --------
    1. First try to pass `include_embeddings=True` (or common variants) to
       `model.forward`. If the returned dict contains a pair-shaped tensor,
       use that.
    2. Otherwise, register a forward hook on every `PairUpdateBlock`; the
       last invocation before diffusion is the final pair repr.
    """

    _PAIR_KEYS = (
        "pair_embedding",
        "pair_embeddings",
        "z",
        "pair_repr",
        "pair_representation",
    )
    _KWARG_CANDIDATES = ("include_embeddings", "return_embeddings", "output_pair")

    def __init__(self):
        self._hooks: list[Any] = []
        self._captured: list[torch.Tensor] = []
        self._pair_block_cls = None
        try:
            from transformers.models.esmfold2.modeling_esmfold2_common import (
                PairUpdateBlock,
            )

            self._pair_block_cls = PairUpdateBlock
        except Exception:
            pass

    def register_hooks(self, model: torch.nn.Module) -> None:
        if self._pair_block_cls is None:
            return

        def _hook(_module, _inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(t) and t.ndim == 4:  # [B, L, L, C]
                # Keep only the most recent invocation. With num_loops=20,
                # PairUpdateBlock fires 20+ times per fold; storing them all
                # would balloon GPU memory (each is [L, L, C_z]).
                self._captured.clear()
                self._captured.append(t.detach())

        for m in model.modules():
            if isinstance(m, self._pair_block_cls):
                self._hooks.append(m.register_forward_hook(_hook))

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def find_kwarg(self, model: torch.nn.Module) -> str | None:
        """Detect which kwarg (if any) enables pair-embedding return."""
        import inspect

        try:
            sig = inspect.signature(model.forward)
        except (TypeError, ValueError):
            return None
        for k in self._KWARG_CANDIDATES:
            if k in sig.parameters:
                return k
        return None

    def extract_from_output(self, output: dict) -> torch.Tensor | None:
        for key in self._PAIR_KEYS:
            v = output.get(key) if isinstance(output, dict) else None
            if torch.is_tensor(v) and v.ndim == 4:
                return v.detach()
        return None

    def last_hook_pair(self) -> torch.Tensor | None:
        return self._captured[-1] if self._captured else None


# =============================================================================
# Interface cropping
# =============================================================================


def _token_level_coords(
    sample_atom_coords: torch.Tensor,  # [Bm, A, 3]
    distogram_atom_idx: torch.Tensor,  # [B, L]
) -> torch.Tensor:
    """Return per-token representative-atom coordinates. Shape: [L, 3].

    Uses the first sample (index 0). Assumes B=1.
    """
    coords = sample_atom_coords[0]                 # [A, 3]
    atom_idx = distogram_atom_idx[0].long()        # [L]
    return coords[atom_idx]                        # [L, 3]


def _split_chains(asym_id: torch.Tensor) -> dict[int, torch.Tensor]:
    """asym_id: [B, L] -> {chain_id: LongTensor of token positions}."""
    ids = asym_id[0]
    out: dict[int, torch.Tensor] = {}
    for cid in torch.unique(ids).tolist():
        out[int(cid)] = torch.nonzero(ids == cid, as_tuple=False).squeeze(-1)
    return out


def crop_interface_pair(
    pair: torch.Tensor,                # [B, L, L, C]  (or [L, L, C])
    features: dict[str, torch.Tensor],
    output: dict[str, torch.Tensor],
    cutoff: float,
    include_ligand_self_block: bool,
    include_protein_self_block: bool,
    save_dtype: torch.dtype,
    sample_idx: int = 0,
) -> tuple[
    torch.Tensor,     # pair_crop [K, C]
    torch.Tensor,     # pair_indices [K, 2]
    torch.Tensor,     # interface_prot_token_indices [N_iface] int64, 0-based
    torch.Tensor,     # ligand_token_indices [N_lig] int64, 0-based
    int,              # n_prot_kept
    int,              # n_lig
    int,              # prot_chain_id
    int,              # lig_chain_id
]:
    """Return (pair_crop [K, C], pair_indices [K, 2], n_prot_kept, n_lig, prot_id, lig_id).

    Interface criterion (pure distance cutoff):
      A protein residue is kept iff its representative atom is within
      `cutoff` angstroms of ANY ligand heavy atom (each ligand token = one
      heavy atom in ESMFold2). Ligand tokens are always all kept.

    Then emit:
      - pair[interface_prot, all_lig]         (protein rows × ligand cols)
      - pair[all_lig, interface_prot]         (symmetric)
      - pair[all_lig, all_lig]                (optional; usually cheap)
      - pair[interface_prot, interface_prot]  (optional; expensive, off by default)
    """
    if pair.ndim == 4:
        pair = pair[0]                             # [L, L, C]
    pair = pair.detach().to("cpu")
    L = pair.shape[0]

    from esm.models.esmfold2.constants import MOL_TYPE_NONPOLYMER

    mol_type = features["mol_type"][0].cpu()       # [L]
    asym_id = features["asym_id"][0].cpu()         # [L]

    is_lig = mol_type == MOL_TYPE_NONPOLYMER
    is_prot = ~is_lig
    prot_idx = torch.nonzero(is_prot, as_tuple=False).squeeze(-1)
    lig_idx = torch.nonzero(is_lig, as_tuple=False).squeeze(-1)
    n_prot, n_lig = int(prot_idx.numel()), int(lig_idx.numel())

    if n_prot == 0 or n_lig == 0:
        empty = torch.empty(0, pair.shape[-1], dtype=save_dtype)
        empty_idx = torch.empty(0, 2, dtype=torch.long)
        empty_tok = torch.empty(0, dtype=torch.long)
        return empty, empty_idx, empty_tok, lig_idx, 0, n_lig, -1, -1

    prot_chain_id = int(asym_id[prot_idx[0]].item())
    lig_chain_id = int(asym_id[lig_idx[0]].item())

    # Pick which diffusion sample to crop against (matters for
    # num_diffusion_samples > 1)
    sample_coords = output["sample_atom_coords"][sample_idx : sample_idx + 1]
    tok_coords = _token_level_coords(
        sample_coords, features["distogram_atom_idx"]
    ).cpu().float()                                # [L, 3]

    lig_c = tok_coords[lig_idx]                    # [n_lig, 3]
    prot_c = tok_coords[prot_idx]                  # [n_prot, 3]

    # Min-distance from each protein residue to any ligand heavy atom
    dmat = torch.cdist(prot_c, lig_c)              # [n_prot, n_lig]
    prot_min_dist, _ = dmat.min(dim=1)             # [n_prot]

    keep_mask = prot_min_dist <= cutoff
    interface_prot = prot_idx[keep_mask]

    keep_rows: list[torch.Tensor] = []
    keep_pairs: list[torch.Tensor] = []

    def _add_block(rows: torch.Tensor, cols: torch.Tensor) -> None:
        if rows.numel() == 0 or cols.numel() == 0:
            return
        block = pair[rows][:, cols]                # [nR, nC, C]
        nR, nC, C = block.shape
        keep_rows.append(block.reshape(nR * nC, C).to(save_dtype))
        ii = rows.view(-1, 1).expand(nR, nC).reshape(-1)
        jj = cols.view(1, -1).expand(nR, nC).reshape(-1)
        keep_pairs.append(torch.stack([ii, jj], dim=1))

    _add_block(interface_prot, lig_idx)
    _add_block(lig_idx, interface_prot)

    if include_ligand_self_block:
        _add_block(lig_idx, lig_idx)
    if include_protein_self_block:
        _add_block(interface_prot, interface_prot)

    if not keep_rows:
        pair_crop = torch.empty(0, pair.shape[-1], dtype=save_dtype)
        pair_indices = torch.empty(0, 2, dtype=torch.long)
    else:
        pair_crop = torch.cat(keep_rows, dim=0)
        pair_indices = torch.cat(keep_pairs, dim=0)

    return (
        pair_crop,
        pair_indices,
        interface_prot,          # token indices of interface protein residues
        lig_idx,                 # token indices of all ligand atoms
        int(interface_prot.numel()),
        n_lig,
        prot_chain_id,
        lig_chain_id,
    )


# =============================================================================
# Fold one item
# =============================================================================


def _split_protein_chains(seq: str) -> list[str]:
    chains = [chain.strip() for chain in seq.split(",")]
    if not chains or any(not chain for chain in chains):
        raise ValueError("protein sequence contains an empty comma-delimited chain")
    return chains


def _build_spi(seq: str, smiles: str) -> StructurePredictionInput:
    protein_inputs = [
        ProteinInput(id=f"P{index + 1}", sequence=chain)
        for index, chain in enumerate(_split_protein_chains(seq))
    ]
    return StructurePredictionInput(
        sequences=[*protein_inputs, LigandInput(id="L", smiles=smiles)]
    )


def _global_protein_residue_indices(
    features: dict[str, torch.Tensor], protein_token_indices: torch.Tensor
) -> torch.Tensor:
    """Map full-complex protein token positions to concatenated-chain rows."""
    from esm.models.esmfold2.constants import MOL_TYPE_NONPOLYMER

    mol_type = features["mol_type"][0].detach().cpu()
    all_protein_tokens = torch.nonzero(
        mol_type != MOL_TYPE_NONPOLYMER, as_tuple=False
    ).squeeze(-1)
    requested = protein_token_indices.detach().cpu().to(torch.long)
    positions = torch.searchsorted(all_protein_tokens, requested)
    if positions.numel() and (
        int(positions.max()) >= len(all_protein_tokens)
        or not torch.equal(all_protein_tokens[positions], requested)
    ):
        raise ValueError("interface protein token is absent from protein token axis")
    return positions.to(torch.long)


def _cast_features_to_model_dtype(
    features: dict[str, torch.Tensor], model: torch.nn.Module
) -> dict[str, torch.Tensor]:
    """Cast float32 feature tensors to the model's parameter dtype.

    `prepare_esmfold2_input` returns features in fp32. When the model is
    loaded in bf16/fp16, the forward crashes with a matmul dtype mismatch.
    We only cast floating-point tensors; integer tensors (asym_id, res_type,
    atom_to_token, ...) and boolean masks are left as-is.
    """
    try:
        model_dtype = next(p for p in model.parameters() if p.is_floating_point()).dtype
    except StopIteration:
        return features
    out: dict[str, torch.Tensor] = {}
    for k, v in features.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != model_dtype:
            out[k] = v.to(model_dtype)
        else:
            out[k] = v
    return out


def _pick_best_sample(output: dict, n_samples: int, metric: str = "iptm") -> int:
    """Return index in [0, n_samples) of the best diffusion sample by `metric`."""
    if n_samples <= 1:
        return 0
    key_map = {"iptm": "iptm", "ptm": "ptm", "plddt": "plddt"}
    key = key_map.get(metric, "iptm")
    t = output.get(key)
    if t is None:
        # metric unavailable -> keep sample 0
        return 0
    if key == "plddt":
        # plddt: [Bm, L], reduce over L
        scores = t.detach().float().mean(dim=-1)
    else:
        scores = t.detach().float()
    if scores.numel() < n_samples:
        return 0
    return int(scores.view(-1)[:n_samples].argmax().item())


def fold_one(
    model: torch.nn.Module,
    cfg: dict,
    item_id: str,
    seq: str,
    smiles: str,
    builder: ESMFold2InputBuilder | None = None,
    source_id: str | None = None,
) -> FoldResult:
    t0 = time.perf_counter()
    builder = builder or ESMFold2InputBuilder()
    fcfg = cfg["folding"]
    pcfg = cfg["pair_extraction"]
    result = FoldResult(item_id=item_id, ok=False, source_id=source_id)

    # Track everything that may hold GPU memory, so `finally` can clear it
    # even if we bail out mid-forward.
    capture: PairCapture | None = None
    features: dict | None = None
    output: dict | None = None
    pair: torch.Tensor | None = None

    try:
        spi = _build_spi(seq, smiles)
        features, chain_infos = builder.prepare_input(
            spi, seed=fcfg.get("seed"), device=model.device
        )
        # NOTE: don't pre-cast features. ESMFold2 forward mixes fp32 tensors
        # internally, so a fixed cast is either insufficient or too aggressive.
        # `torch.autocast` (below) handles the mix at op granularity.
        t_prep = time.perf_counter()

        capture = PairCapture()
        if pcfg["source"] in ("auto", "hook"):
            capture.register_hooks(model)

        fwd_kwargs = dict(
            num_loops=fcfg["num_loops"],
            num_sampling_steps=fcfg["num_sampling_steps"],
            num_diffusion_samples=fcfg["num_diffusion_samples"],
            msa_max_depth=fcfg.get("msa_max_depth"),
            msa_column_mask_rate=fcfg.get("msa_column_mask_rate", 0.1),
            msa_subsample_at_inference=fcfg.get("msa_max_depth") is not None,
        )
        if fcfg.get("lm_mask_pct") is not None:
            fwd_kwargs["lm_mask_pct"] = fcfg["lm_mask_pct"]

        kw = capture.find_kwarg(model)
        if pcfg["source"] in ("auto", "forward_output") and kw is not None:
            fwd_kwargs[kw] = True

        from esm.models.esmfold2.processor import _lm_dropout_context

        # Use autocast rather than pre-casting features. ESMFold2's forward
        # constructs some tensors internally (position embeddings, MSA
        # features, etc.) in fp32; a fixed-dtype input cast leaves those on
        # a collision course with bf16 weights. autocast handles the mix
        # inside every op.
        model_dtype = next(
            (p.dtype for p in model.parameters() if p.is_floating_point()),
            torch.float32,
        )
        use_autocast = model_dtype in (torch.bfloat16, torch.float16)

        with torch.no_grad():
            with _lm_dropout_context(model, fcfg.get("lm_dropout")):
                if use_autocast:
                    with torch.autocast(device_type="cuda", dtype=model_dtype):
                        output = model(**features, **fwd_kwargs)
                else:
                    output = model(**features, **fwd_kwargs)
        capture.remove_hooks()
        t_fwd = time.perf_counter()

        # --- pair ---
        pair = capture.extract_from_output(output)
        if pair is None:
            pair = capture.last_hook_pair()
        if pair is None:
            raise RuntimeError(
                "No pair embedding available. Check `include_embeddings` kwarg "
                "or PairUpdateBlock hook."
            )
        pair_full_shape = tuple(pair.shape[-3:])

        # --- pick best diffusion sample ---
        n_samples = int(fcfg["num_diffusion_samples"])
        best_idx = _pick_best_sample(
            output, n_samples, metric=fcfg.get("best_sample_metric", "iptm")
        )

        # --- interface crop against the chosen sample ---
        (
            pair_crop,
            pair_indices,
            iface_prot_tok,
            lig_tok,
            n_prot,
            n_lig,
            prot_id,
            lig_id,
        ) = crop_interface_pair(
            pair,
            features,
            output,
            cutoff=pcfg["interface_cutoff_angstrom"],
            include_ligand_self_block=pcfg["include_ligand_self_block"],
            include_protein_self_block=pcfg["include_protein_self_block"],
            save_dtype=_DTYPE_MAP[pcfg["save_dtype"]],
            sample_idx=best_idx,
        )
        pair = None
        t_crop = time.perf_counter()

        # --- decode to MolecularComplex + CIF (best sample only) ---
        mc_all = builder.decode(
            output,
            features,
            chain_infos,
            num_diffusion_samples=n_samples,
            complex_id=item_id,
        )
        mc_list = mc_all if isinstance(mc_all, list) else [mc_all]
        mc_result = mc_list[best_idx]

        cif_str = mc_result.complex.to_mmcif()
        t_decode = time.perf_counter()

        result.ok = True
        result.cif = cif_str
        result.plddt = mc_result.plddt.detach().cpu()
        result.ptm = mc_result.ptm
        result.iptm = mc_result.iptm
        if mc_result.pae is not None:
            from esm.models.esmfold2.constants import MOL_TYPE_NONPOLYMER

            pae = mc_result.pae.detach().cpu().float()
            mol_type_cpu = features["mol_type"][0].detach().cpu()
            protein_all = torch.nonzero(
                mol_type_cpu != MOL_TYPE_NONPOLYMER, as_tuple=False
            ).squeeze(-1)
            ligand_all = torch.nonzero(
                mol_type_cpu == MOL_TYPE_NONPOLYMER, as_tuple=False
            ).squeeze(-1)
            if protein_all.numel() and ligand_all.numel():
                protein_to_ligand = pae[protein_all][:, ligand_all]
                ligand_to_protein = pae[ligand_all][:, protein_all]
                result.min_ipae_protein_to_ligand = float(
                    protein_to_ligand.min().item()
                )
                result.min_ipae_ligand_to_protein = float(
                    ligand_to_protein.min().item()
                )
                result.min_ipae = min(
                    result.min_ipae_protein_to_ligand,
                    result.min_ipae_ligand_to_protein,
                )
        result.pair_crop = pair_crop
        result.pair_indices = pair_indices
        result.pair_full_shape = pair_full_shape
        result.n_protein_tokens = n_prot
        result.n_ligand_tokens = n_lig
        result.protein_chain_id = prot_id
        result.ligand_chain_id = lig_id
        result.interface_protein_token_indices = iface_prot_tok.tolist()
        # ESMFold2 residue_index restarts at each chain. The ESMC file stores
        # chain embeddings concatenated in input-chain order, so use the
        # ordinal among all protein tokens instead of residue_index itself.
        global_residue_indices = _global_protein_residue_indices(
            features, iface_prot_tok
        )
        expected_residues = sum(len(chain) for chain in _split_protein_chains(seq))
        from esm.models.esmfold2.constants import MOL_TYPE_NONPOLYMER

        actual_residues = int(
            (features["mol_type"][0] != MOL_TYPE_NONPOLYMER).sum().item()
        )
        if actual_residues != expected_residues:
            raise ValueError(
                f"protein token count {actual_residues} != input residue count "
                f"{expected_residues}"
            )
        result.interface_protein_residue_indices = global_residue_indices.tolist()
        result.ligand_token_indices = lig_tok.tolist()
        result.timings = {
            "prep_s": t_prep - t0,
            "fwd_s": t_fwd - t_prep,
            "crop_s": t_crop - t_fwd,
            "decode_s": t_decode - t_crop,
            "total_s": t_decode - t0,
            "n_diffusion_samples": n_samples,
            "best_sample_idx": best_idx,
        }
    except torch.cuda.OutOfMemoryError as e:
        result.error = f"OOM: {e}"
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    finally:
        # Explicitly drop every ref that may hold GPU memory. Hooks in
        # particular retain GPU tensors in their closure — if we leave them
        # registered after an exception, every subsequent item leaks the
        # entire pair stack.
        if capture is not None:
            capture.remove_hooks()
            capture._captured.clear()
        del pair, output, features, capture
        torch.cuda.empty_cache()
        gc.collect()

    result.timings.setdefault("total_s", time.perf_counter() - t0)
    return result


# =============================================================================
# Saving
# =============================================================================


def content_id(seq: str, smiles: str) -> str:
    """Deterministic 16-char id from sequence + SMILES (dedupes identical inputs)."""
    import hashlib

    h = hashlib.sha256()
    h.update(seq.encode())
    h.update(b"|")
    h.update(smiles.encode())
    return h.hexdigest()[:16]


def _shard_for(item_id: str, num_shards: int) -> str:
    """Deprecated. Kept for backward compat with any external callers.

    We now put each item in its own directory (see `result_paths`) rather
    than bucketing by hash prefix — 1.4M small directories is fine on
    modern filesystems and makes lookup trivial.
    """
    width = max(2, len(f"{num_shards - 1:x}"))
    try:
        n = int(item_id[: max(2, width)], 16) % num_shards
    except ValueError:
        import hashlib

        n = int(hashlib.md5(item_id.encode()).hexdigest(), 16) % num_shards
    return f"{n:0{width}x}"


def result_paths(cfg: dict, item_id: str) -> dict[str, Path]:
    """Return output paths. Each item lives in its own directory named by
    `item_id` (the 16-char content hash), which keeps every complex's cif +
    pair.pt + meta.json colocated and makes downstream lookup trivial."""
    root = Path(cfg["output"]["root"])
    base = root / item_id
    return {
        "dir": base,
        "cif": base / f"{item_id}.cif",
        "pair": base / f"{item_id}.pair.pt",
        "meta": base / f"{item_id}.meta.json",
    }


def already_done(cfg: dict, item_id: str) -> bool:
    p = result_paths(cfg, item_id)
    ok = True
    if cfg["output"]["save_cif"]:
        ok = ok and p["cif"].exists()
    if cfg["output"]["save_pair"]:
        ok = ok and p["pair"].exists()
    return ok


def save_result(cfg: dict, result: FoldResult) -> None:
    if not result.ok:
        return
    p = result_paths(cfg, result.item_id)
    p["dir"].mkdir(parents=True, exist_ok=True)

    if cfg["output"]["save_cif"] and result.cif is not None:
        with open(p["cif"], "w") as f:
            f.write(result.cif)

    if cfg["output"]["save_pair"] and result.pair_crop is not None:
        torch.save(
            {
                "pair_crop": result.pair_crop,          # [K, C_z] fp16
                "pair_indices": result.pair_indices,    # [K, 2] int64
                "full_shape": result.pair_full_shape,   # (L, L, C_z)
                "n_protein_tokens": result.n_protein_tokens,
                "n_ligand_tokens": result.n_ligand_tokens,
                "protein_chain_id": result.protein_chain_id,
                "ligand_chain_id": result.ligand_chain_id,
                # These fields were historically only present in meta.json.
                # Keep them in pair.pt as well so downstream datasets do not
                # need a second filesystem read for every training example.
                "interface_protein_token_indices": torch.tensor(
                    result.interface_protein_token_indices or [],
                    dtype=torch.long,
                ),
                "interface_protein_residue_indices": torch.tensor(
                    result.interface_protein_residue_indices or [],
                    dtype=torch.long,
                ),
                "ligand_token_indices": torch.tensor(
                    result.ligand_token_indices or [],
                    dtype=torch.long,
                ),
            },
            p["pair"],
        )

    if cfg["output"]["save_metadata"]:
        meta = {
            "item_id": result.item_id,
            "source_id": result.source_id,
            "ptm": result.ptm,
            "iptm": result.iptm,
            "min_ipae": result.min_ipae,
            "min_ipae_protein_to_ligand": (
                result.min_ipae_protein_to_ligand
            ),
            "min_ipae_ligand_to_protein": (
                result.min_ipae_ligand_to_protein
            ),
            "plddt_mean": float(result.plddt.mean()) if result.plddt is not None else None,
            "n_protein_tokens": result.n_protein_tokens,
            "n_ligand_tokens": result.n_ligand_tokens,
            "pair_full_shape": result.pair_full_shape,
            "pair_kept_pairs": (
                int(result.pair_crop.shape[0]) if result.pair_crop is not None else 0
            ),
            # 0-based token indices selected by the interface crop. These are
            # positions into the full [L] token axis of pair/single embeddings
            # and match `pair_indices` in the .pair.pt file.
            "interface_protein_token_indices": result.interface_protein_token_indices,
            "interface_protein_residue_indices": (
                result.interface_protein_residue_indices
            ),
            "ligand_token_indices": result.ligand_token_indices,
            "timings": result.timings,
        }
        with open(p["meta"], "w") as f:
            json.dump(meta, f, indent=2)


__all__ = [
    "load_config",
    "load_model",
    "fold_one",
    "save_result",
    "already_done",
    "result_paths",
    "content_id",
    "FoldResult",
]
