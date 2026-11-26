"""PairUpdateBlock affinity baseline."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(values.dtype)
    return (values * weights).sum(dim=(1, 2)) / weights.sum(
        dim=(1, 2)
    ).clamp_min(1.0)


def _masked_max(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = values.masked_fill(~mask.unsqueeze(-1), -torch.inf)
    result = masked.amax(dim=(1, 2))
    return torch.where(torch.isfinite(result), result, torch.zeros_like(result))


def _masked_node_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pool token features with an explicit role/availability mask."""
    if values.ndim != 3 or mask.shape != values.shape[:2]:
        raise ValueError("node values/mask must have shapes [B, N, D]/[B, N]")
    weights = mask.unsqueeze(-1).to(values.dtype)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _masked_node_max(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Max-pool token features while returning zero for an empty role."""
    if values.ndim != 3 or mask.shape != values.shape[:2]:
        raise ValueError("node values/mask must have shapes [B, N, D]/[B, N]")
    masked = values.masked_fill(~mask.unsqueeze(-1), -torch.inf)
    result = masked.amax(dim=1)
    return torch.where(torch.isfinite(result), result, torch.zeros_like(result))


class _RoleAwareESMCFusion(nn.Module):
    """Fuse receptor and partner ESMC embeddings as a bounded late residual.

    The pair trunk remains the structural path. This branch pools the two
    biological roles independently and exposes symmetric interaction features
    to a small MLP. Its final projection is zero initialized, so enabling the
    branch preserves a loaded checkpoint exactly at step zero.
    """

    def __init__(
        self,
        *,
        single_dim: int,
        pair_dim: int,
        hidden_dim: int,
        pooling: str,
        dropout: float,
        residual_limit: float,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("esmc_role_fusion_hidden_dim must be positive")
        if pooling not in {"mean", "mean_max"}:
            raise ValueError(
                "esmc_role_fusion_pooling must be 'mean' or 'mean_max'"
            )
        if residual_limit <= 0.0:
            raise ValueError("esmc_role_fusion_limit must be positive")
        self.pooling = pooling
        self.residual_limit = float(residual_limit)
        self.node_projection = nn.Sequential(
            nn.LayerNorm(single_dim),
            nn.Linear(single_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        complex_feature_dim = hidden_dim * (4 if pooling == "mean" else 6)
        self.complex_adapter = nn.Sequential(
            nn.LayerNorm(complex_feature_dim),
            nn.Linear(complex_feature_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, pair_dim, bias=False),
        )
        nn.init.zeros_(self.complex_adapter[-1].weight)

    def forward(
        self,
        single: torch.Tensor,
        receptor_mask: torch.Tensor,
        partner_mask: torch.Tensor,
    ) -> torch.Tensor:
        if bool((receptor_mask.sum(dim=1) == 0).any()):
            raise ValueError("ESMC role fusion received an empty receptor")
        if bool((partner_mask.sum(dim=1) == 0).any()):
            raise ValueError(
                "ESMC role fusion requires partner ESMC features for every case"
            )
        projected = self.node_projection(single)
        receptor_mean = _masked_node_mean(projected, receptor_mask)
        partner_mean = _masked_node_mean(projected, partner_mask)
        parts = [
            receptor_mean,
            partner_mean,
            (receptor_mean - partner_mean).abs(),
            receptor_mean * partner_mean,
        ]
        if self.pooling == "mean_max":
            parts.extend(
                [
                    _masked_node_max(projected, receptor_mask),
                    _masked_node_max(projected, partner_mask),
                ]
            )
        raw_residual = self.complex_adapter(torch.cat(parts, dim=-1))
        return self.residual_limit * torch.tanh(
            raw_residual / self.residual_limit
        )


class _CrossAttentiveESMCFusion(nn.Module):
    """Learn a bounded late residual from bidirectional chain matching.

    Mean/max pooling in :class:`_RoleAwareESMCFusion` summarizes each chain
    independently.  That is useful for chain identity, but it cannot express
    whether a particular receptor residue is compatible with a particular
    partner residue.  This branch performs a lightweight, single-head,
    bidirectional cross-attention over frozen ESMC tokens before pooling.  The
    final projection is zero initialized so that adding the branch to an old
    checkpoint preserves its predictions exactly at initialization.
    """

    def __init__(
        self,
        *,
        single_dim: int,
        pair_dim: int,
        hidden_dim: int,
        dropout: float,
        residual_limit: float,
        attention_temperature: float,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("esmc_cross_fusion_hidden_dim must be positive")
        if residual_limit <= 0.0:
            raise ValueError("esmc_cross_fusion_limit must be positive")
        if attention_temperature <= 0.0:
            raise ValueError(
                "esmc_cross_fusion_attention_temperature must be positive"
            )
        self.residual_limit = float(residual_limit)
        self.attention_temperature = float(attention_temperature)
        self.node_projection = nn.Sequential(
            nn.LayerNorm(single_dim),
            nn.Linear(single_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        # Raw role means, attended role means, and symmetric interaction
        # statistics retain direction while remaining compact.
        complex_feature_dim = 8 * hidden_dim
        self.complex_adapter = nn.Sequential(
            nn.LayerNorm(complex_feature_dim),
            nn.Linear(complex_feature_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, pair_dim, bias=False),
        )
        nn.init.zeros_(self.complex_adapter[-1].weight)

    def _attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_mask: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Score and softmax in fp32: cached ESMC features and the affinity head
        # normally run in bf16, while an N x N softmax is sensitive to reduced
        # precision and fully padded query rows.
        scale = (query.shape[-1] ** -0.5) / self.attention_temperature
        scores = torch.bmm(
            query.float(), key.float().transpose(1, 2)
        ) * scale
        valid = query_mask.unsqueeze(2) & key_mask.unsqueeze(1)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = weights * valid.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(weights.dtype).eps
        )
        return torch.bmm(weights.to(value.dtype), value)

    def forward(
        self,
        single: torch.Tensor,
        receptor_mask: torch.Tensor,
        partner_mask: torch.Tensor,
    ) -> torch.Tensor:
        if bool((receptor_mask.sum(dim=1) == 0).any()):
            raise ValueError("ESMC cross fusion received an empty receptor")
        if bool((partner_mask.sum(dim=1) == 0).any()):
            raise ValueError(
                "ESMC cross fusion requires partner ESMC features for every case"
            )
        projected = self.node_projection(single)
        query = self.query(projected)
        key = self.key(projected)
        value = self.value(projected)
        receptor_context = self._attend(
            query, key, value, receptor_mask, partner_mask
        )
        partner_context = self._attend(
            query, key, value, partner_mask, receptor_mask
        )
        receptor_mean = _masked_node_mean(projected, receptor_mask)
        partner_mean = _masked_node_mean(projected, partner_mask)
        receptor_context_mean = _masked_node_mean(
            receptor_context, receptor_mask
        )
        partner_context_mean = _masked_node_mean(
            partner_context, partner_mask
        )
        parts = [
            receptor_mean,
            partner_mean,
            receptor_context_mean,
            partner_context_mean,
            (receptor_mean - partner_mean).abs(),
            receptor_mean * partner_mean,
            (receptor_context_mean - partner_context_mean).abs(),
            receptor_context_mean * partner_context_mean,
        ]
        raw_residual = self.complex_adapter(torch.cat(parts, dim=-1))
        return self.residual_limit * torch.tanh(
            raw_residual / self.residual_limit
        )


class _Entmax15Function(torch.autograd.Function):
    """Exact alpha=1.5 entmax with its stable analytical gradient."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, dim: int) -> torch.Tensor:
        # Threshold/support discovery is intentionally outside the autograd
        # graph. Differentiating through sort and the piecewise support boundary
        # can produce NaN gradients when the active set changes.
        scaled = inputs / 2.0
        sorted_inputs, _ = torch.sort(scaled, dim=dim, descending=True)
        dimension = inputs.shape[dim]
        view_shape = [1] * inputs.ndim
        view_shape[dim] = dimension
        rho = torch.arange(
            1,
            dimension + 1,
            device=inputs.device,
            dtype=inputs.dtype,
        ).view(view_shape)
        mean = sorted_inputs.cumsum(dim=dim) / rho
        mean_sq = sorted_inputs.square().cumsum(dim=dim) / rho
        variance_sum = rho * (mean_sq - mean.square())
        delta = ((1.0 - variance_sum) / rho).clamp_min(0.0)
        taus = mean - delta.sqrt()
        support_size = (taus <= sorted_inputs).sum(dim=dim, keepdim=True)
        support_size = support_size.clamp_min(1)
        tau_star = torch.gather(taus, dim, support_size - 1)
        output = (scaled - tau_star).clamp_min(0.0).square()
        ctx.dim = dim
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        (output,) = ctx.saved_tensors
        # For alpha=1.5, the generalized derivative is sqrt(p). This avoids
        # differentiating through sort/sqrt at inactive support boundaries.
        generalized_derivative = output.sqrt()
        grad_input = grad_output * generalized_derivative
        denominator = generalized_derivative.sum(
            dim=ctx.dim, keepdim=True
        ).clamp_min(torch.finfo(generalized_derivative.dtype).eps)
        correction = grad_input.sum(dim=ctx.dim, keepdim=True) / denominator
        grad_input = grad_input - correction * generalized_derivative
        return grad_input, None


def _masked_entmax15_pool(
    values: torch.Tensor,
    mask: torch.Tensor,
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool pair cells with exact alpha=1.5 entmax attention.

    The entmax transform is evaluated in fp32 for stable sorting, while the
    final weighted sum follows ``values.dtype``.  Empty masks produce an exact
    zero vector and zero support fraction.
    """
    if values.ndim != 4 or mask.shape != values.shape[:3]:
        raise ValueError("values/mask must have shapes [B, N, N, D]/[B, N, N]")
    if logits.shape != mask.shape:
        raise ValueError("entmax logits and mask must have the same shape")
    if temperature <= 0.0:
        raise ValueError("entmax temperature must be positive")

    batch_size, _, _, pair_dim = values.shape
    flat_values = values.reshape(batch_size, -1, pair_dim)
    flat_mask = mask.reshape(batch_size, -1).bool()
    scores = logits.reshape(batch_size, -1).float() / temperature
    scores = scores.masked_fill(~flat_mask, -1.0e9)
    weights = _Entmax15Function.apply(scores, -1)
    weights = weights * flat_mask.to(weights.dtype)
    normalizer = weights.sum(dim=-1, keepdim=True)
    has_values = flat_mask.any(dim=-1, keepdim=True)
    weights = torch.where(
        has_values,
        weights / normalizer.clamp_min(torch.finfo(weights.dtype).eps),
        torch.zeros_like(weights),
    )
    pooled = torch.bmm(
        weights.to(flat_values.dtype).unsqueeze(1), flat_values
    ).squeeze(1)
    support_fraction = (
        (weights > 0).sum(dim=-1).float()
        / flat_mask.sum(dim=-1).clamp_min(1).float()
    )
    return pooled, support_fraction.mean()


def _without_diagonal(mask: torch.Tensor) -> torch.Tensor:
    """Remove self-pairs from a square pair mask without changing padding."""
    if mask.ndim != 3 or mask.shape[1] != mask.shape[2]:
        raise ValueError("pair mask must have shape [batch, nodes, nodes]")
    diagonal = torch.eye(mask.shape[1], dtype=torch.bool, device=mask.device)
    return mask & ~diagonal.unsqueeze(0)


def _binary_contact_map(
    coordinates: torch.Tensor,
    pair_mask: torch.Tensor,
    cutoff_angstrom: float,
    *,
    exclude_diagonal: bool = True,
) -> torch.Tensor:
    """Build a symmetric binary distance contact map for valid token pairs."""
    if coordinates.ndim != 3 or coordinates.shape[-1] != 3:
        raise ValueError("token_coordinates must have shape [batch, nodes, 3]")
    if coordinates.shape[:2] != pair_mask.shape[:2]:
        raise ValueError("token_coordinates and pair_mask node shapes differ")
    with torch.autocast(device_type=coordinates.device.type, enabled=False):
        distances = torch.cdist(coordinates.float(), coordinates.float())
    contacts = (distances <= cutoff_angstrom) & pair_mask
    return _without_diagonal(contacts) if exclude_diagonal else contacts


def _group_dropout(
    values: torch.Tensor,
    group_index: torch.Tensor | None,
    probability: float,
    *,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop complete pooled branches with one shared gate per loss group."""
    scale, keep_fraction = _group_dropout_scale(
        group_index,
        values.shape[0],
        probability,
        training=training,
        reference=values,
    )
    return values * scale.unsqueeze(-1), keep_fraction


def _group_dropout_scale(
    group_index: torch.Tensor | None,
    batch_size: int,
    probability: float,
    *,
    training: bool,
    reference: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one inverted-dropout scale per case, shared within each group."""
    if not training or probability == 0.0:
        return reference.new_ones(batch_size), reference.new_ones(())
    if group_index is None:
        raise ValueError("group-level dropout requires loss_group_index")
    if group_index.ndim != 1 or group_index.shape[0] != batch_size:
        raise ValueError("loss_group_index must have one value per case")
    unique_groups, inverse = torch.unique(
        group_index, sorted=True, return_inverse=True
    )
    keep = torch.rand(unique_groups.numel(), device=reference.device) >= probability
    scale = keep.to(reference.dtype) / (1.0 - probability)
    return scale[inverse], keep.float().mean()


class AffinityPairModel(nn.Module):
    architecture = "pairupdate_v1"

    def _after_pair_block(
        self,
        pair: torch.Tensor,
        pair_block_mask: torch.Tensor,
        block_index: int,
    ) -> torch.Tensor:
        """Optional architecture-specific residual after a PairUpdateBlock.

        Historical models deliberately use the identity implementation.  New
        architectures can override this narrow hook without copying the large
        and heavily tested pair-trunk forward path or changing old state-dict
        contracts.
        """
        del pair_block_mask, block_index
        return pair

    def __init__(
        self,
        input_pair_dim: int = 256,
        single_dim: int = 2560,
        pair_dim: int = 256,
        num_pair_blocks: int = 2,
        expansion_ratio: int = 4,
        dropout: float = 0.1,
        include_pp_pool: bool = True,
        exclude_pp_diagonal_from_pooling: bool = False,
        pp_pool_group_dropout: float = 0.0,
        gradient_checkpointing: bool = False,
        exclude_pp_from_pair_blocks: bool = False,
        pp_pair_block_context_tasks: list[str] | None = None,
        include_partner_single_features: bool = False,
        pp_update_group_dropout: float = 0.0,
        include_ll_max_pool: bool = False,
        exclude_ll_diagonal_from_pooling: bool = False,
        pair_pooling_strategy: str = "legacy_mean_max",
        entmax_temperature: float = 1.0,
        include_contact_map_weighting: bool = False,
        contact_map_cutoff_angstrom: float = 8.0,
        contact_map_exclude_diagonal: bool = True,
        include_distogram_features: bool = False,
        num_distogram_bins: int = 64,
        min_dist_angstrom: float = 2.0,
        max_dist_angstrom: float = 22.0,
        distogram_hidden_dim: int = 64,
        distogram_gate_init: float = -2.0,
        distogram_fusion: str = "gated_add",
        distogram_conditioning_expansion_ratio: int = 2,
        include_esmc_role_fusion: bool = False,
        esmc_role_fusion_pooling: str = "mean",
        esmc_role_fusion_hidden_dim: int = 128,
        esmc_role_fusion_limit: float = 0.5,
        esmc_role_fusion_dropout: float | None = None,
        include_esmc_cross_fusion: bool = False,
        esmc_cross_fusion_hidden_dim: int = 64,
        esmc_cross_fusion_limit: float = 0.5,
        esmc_cross_fusion_dropout: float | None = None,
        esmc_cross_fusion_attention_temperature: float = 1.0,
        use_modality_task_fusion_gates: bool = False,
        modality_task_fusion_gate_limit: float = 1.0,
        use_modality_task_residual_heads: bool = False,
        modality_task_residual_hidden_dim: int = 64,
        modality_classification_residual_limit: float | None = None,
        trainable_modality_task_residual_heads: list[str] | None = None,
        use_modality_shared_representation_adapters: bool = False,
        modality_shared_adapter_hidden_dim: int = 32,
        modality_shared_adapter_limit: float = 0.5,
        trainable_modality_shared_adapters: list[str] | None = None,
        use_modality_task_representation_adapters: bool = False,
        modality_task_adapter_hidden_dim: int = 32,
        modality_task_adapter_limit: float = 0.5,
        modality_task_adapter_limits: dict[str, float] | None = None,
        trainable_modality_task_adapters: list[str] | None = None,
        use_modality_task_readout_experts: bool = False,
        modality_task_readout_expert_hidden_dim: int = 64,
        modality_task_readout_expert_limit: float = 0.5,
        trainable_modality_task_readout_experts: list[str] | None = None,
        freeze_base_for_modality_residual_heads: bool = False,
        trainable_base_prefixes: list[str] | None = None,
        use_modality_regression_calibration: bool = False,
        modality_regression_calibration_log_scale_limit: float = 1.0,
        use_source_nuisance_calibration: bool = False,
        source_nuisance_num_sources: int = 0,
        source_nuisance_log_scale_limit: float = 0.25,
        source_nuisance_bias_limit: float = 2.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= pp_pool_group_dropout < 1.0:
            raise ValueError("pp_pool_group_dropout must be in [0, 1)")
        if pp_pool_group_dropout > 0.0 and not include_pp_pool:
            raise ValueError("pp_pool_group_dropout requires include_pp_pool=true")
        if not 0.0 <= pp_update_group_dropout < 1.0:
            raise ValueError("pp_update_group_dropout must be in [0, 1)")
        if pp_update_group_dropout > 0.0 and exclude_pp_from_pair_blocks:
            raise ValueError(
                "pp_update_group_dropout is incompatible with permanently "
                "excluding PP from pair blocks"
            )
        if include_distogram_features and (
            num_distogram_bins < 2
            or distogram_hidden_dim <= 0
            or not min_dist_angstrom < max_dist_angstrom
        ):
            raise ValueError("invalid distogram feature configuration")
        if distogram_fusion not in {"gated_add", "pairwise_conditioning"}:
            raise ValueError(
                "distogram_fusion must be 'gated_add' or "
                "'pairwise_conditioning'"
            )
        if distogram_conditioning_expansion_ratio <= 0:
            raise ValueError(
                "distogram_conditioning_expansion_ratio must be positive"
            )
        if contact_map_cutoff_angstrom <= 0.0:
            raise ValueError("contact_map_cutoff_angstrom must be positive")
        if pair_pooling_strategy not in {
            "legacy_mean_max",
            "entmax15",
            "hybrid_mean_entmax15",
        }:
            raise ValueError(
                "pair_pooling_strategy must be 'legacy_mean_max', "
                "'entmax15', or 'hybrid_mean_entmax15'"
            )
        if entmax_temperature <= 0.0:
            raise ValueError("entmax_temperature must be positive")
        if esmc_role_fusion_pooling not in {"mean", "mean_max"}:
            raise ValueError(
                "esmc_role_fusion_pooling must be 'mean' or 'mean_max'"
            )
        if esmc_role_fusion_hidden_dim <= 0:
            raise ValueError("esmc_role_fusion_hidden_dim must be positive")
        if esmc_role_fusion_limit <= 0.0:
            raise ValueError("esmc_role_fusion_limit must be positive")
        if (
            esmc_role_fusion_dropout is not None
            and not 0.0 <= esmc_role_fusion_dropout < 1.0
        ):
            raise ValueError("esmc_role_fusion_dropout must be in [0, 1)")
        if esmc_cross_fusion_hidden_dim <= 0:
            raise ValueError("esmc_cross_fusion_hidden_dim must be positive")
        if esmc_cross_fusion_limit <= 0.0:
            raise ValueError("esmc_cross_fusion_limit must be positive")
        if (
            esmc_cross_fusion_dropout is not None
            and not 0.0 <= esmc_cross_fusion_dropout < 1.0
        ):
            raise ValueError("esmc_cross_fusion_dropout must be in [0, 1)")
        if esmc_cross_fusion_attention_temperature <= 0.0:
            raise ValueError(
                "esmc_cross_fusion_attention_temperature must be positive"
            )
        if modality_task_fusion_gate_limit <= 0.0:
            raise ValueError(
                "modality_task_fusion_gate_limit must be positive"
            )
        if use_modality_task_fusion_gates and not (
            include_esmc_cross_fusion or include_distogram_features
        ):
            raise ValueError(
                "modality/task fusion gates require cross ESMC or distogram "
                "features"
            )
        if modality_task_residual_hidden_dim <= 0:
            raise ValueError("modality_task_residual_hidden_dim must be positive")
        if modality_shared_adapter_hidden_dim <= 0:
            raise ValueError("modality_shared_adapter_hidden_dim must be positive")
        if modality_shared_adapter_limit <= 0.0:
            raise ValueError("modality_shared_adapter_limit must be positive")
        if modality_task_adapter_hidden_dim <= 0:
            raise ValueError("modality_task_adapter_hidden_dim must be positive")
        if modality_task_adapter_limit <= 0.0:
            raise ValueError("modality_task_adapter_limit must be positive")
        if modality_task_readout_expert_hidden_dim <= 0:
            raise ValueError(
                "modality_task_readout_expert_hidden_dim must be positive"
            )
        if modality_task_readout_expert_limit <= 0.0:
            raise ValueError(
                "modality_task_readout_expert_limit must be positive"
            )
        if (
            modality_classification_residual_limit is not None
            and modality_classification_residual_limit <= 0.0
        ):
            raise ValueError(
                "modality_classification_residual_limit must be positive"
            )
        valid_modality_task_residual_heads = {
            f"{modality}_{task}"
            for modality in ("abag", "protein_peptide", "tcr_pmhc")
            for task in ("regression", "classification")
        }
        selected_task_adapter_limits = {
            str(name): float(value)
            for name, value in (modality_task_adapter_limits or {}).items()
        }
        unknown_task_adapter_limits = (
            set(selected_task_adapter_limits)
            - valid_modality_task_residual_heads
        )
        if unknown_task_adapter_limits:
            raise ValueError(
                "unknown modality/task adapter limits: "
                f"{sorted(unknown_task_adapter_limits)}"
            )
        nonpositive_task_adapter_limits = {
            name: value
            for name, value in selected_task_adapter_limits.items()
            if value <= 0.0
        }
        if nonpositive_task_adapter_limits:
            raise ValueError(
                "modality_task_adapter_limits must be positive: "
                f"{nonpositive_task_adapter_limits}"
            )
        selected_pp_pair_block_context_tasks = {
            str(name) for name in (pp_pair_block_context_tasks or [])
        }
        unknown_pp_context_tasks = (
            selected_pp_pair_block_context_tasks
            - valid_modality_task_residual_heads
        )
        if unknown_pp_context_tasks:
            raise ValueError(
                "unknown PP pair-block context tasks: "
                f"{sorted(unknown_pp_context_tasks)}"
            )
        if (
            selected_pp_pair_block_context_tasks
            and not exclude_pp_from_pair_blocks
        ):
            raise ValueError(
                "pp_pair_block_context_tasks requires "
                "exclude_pp_from_pair_blocks=true; the allow-list selectively "
                "restores PP cells to an otherwise PP-excluded mask"
            )
        if trainable_modality_task_residual_heads is None:
            selected_modality_task_residual_heads = (
                valid_modality_task_residual_heads
            )
        else:
            selected_modality_task_residual_heads = {
                str(name) for name in trainable_modality_task_residual_heads
            }
            if not use_modality_task_residual_heads:
                raise ValueError(
                    "trainable_modality_task_residual_heads requires "
                    "use_modality_task_residual_heads=true"
                )
            unknown_residual_heads = (
                selected_modality_task_residual_heads
                - valid_modality_task_residual_heads
            )
            if unknown_residual_heads:
                raise ValueError(
                    "unknown modality/task residual heads: "
                    f"{sorted(unknown_residual_heads)}"
                )
            if len(selected_modality_task_residual_heads) != len(
                trainable_modality_task_residual_heads
            ):
                raise ValueError(
                    "trainable_modality_task_residual_heads contains duplicates"
                )
        if (
            freeze_base_for_modality_residual_heads
            and not use_modality_task_residual_heads
        ):
            raise ValueError(
                "freeze_base_for_modality_residual_heads requires "
                "use_modality_task_residual_heads=true"
            )
        if (
            use_modality_regression_calibration
            and not use_modality_task_residual_heads
        ):
            raise ValueError(
                "modality regression calibration requires "
                "use_modality_task_residual_heads=true"
            )
        if (
            use_modality_regression_calibration
            and use_source_nuisance_calibration
        ):
            raise ValueError(
                "modality regression calibration and source nuisance "
                "calibration are mutually exclusive"
            )
        if modality_regression_calibration_log_scale_limit <= 0.0:
            raise ValueError(
                "modality regression calibration log-scale limit must be positive"
            )
        if use_source_nuisance_calibration and source_nuisance_num_sources <= 0:
            raise ValueError(
                "source nuisance calibration requires a positive number of sources"
            )
        if source_nuisance_log_scale_limit <= 0.0:
            raise ValueError("source_nuisance_log_scale_limit must be positive")
        if source_nuisance_bias_limit <= 0.0:
            raise ValueError("source_nuisance_bias_limit must be positive")
        if pair_pooling_strategy in {
            "entmax15",
            "hybrid_mean_entmax15",
        } and include_ll_max_pool:
            raise ValueError(
                "include_ll_max_pool must be false with entmax pooling; "
                "the configured LL entmax branch replaces LL max pooling"
            )
        self.num_pair_blocks = num_pair_blocks
        self.include_pp_pool = include_pp_pool
        self.exclude_pp_diagonal_from_pooling = bool(
            exclude_pp_diagonal_from_pooling
        )
        self.pp_pool_group_dropout = float(pp_pool_group_dropout)
        self.gradient_checkpointing = gradient_checkpointing
        self.exclude_pp_from_pair_blocks = bool(exclude_pp_from_pair_blocks)
        self.pp_pair_block_context_tasks = frozenset(
            selected_pp_pair_block_context_tasks
        )
        self.include_partner_single_features = bool(
            include_partner_single_features
        )
        self.pp_update_group_dropout = float(pp_update_group_dropout)
        self.include_ll_max_pool = bool(include_ll_max_pool)
        self.exclude_ll_diagonal_from_pooling = bool(
            exclude_ll_diagonal_from_pooling
        )
        self.pair_pooling_strategy = str(pair_pooling_strategy)
        self.entmax_temperature = float(entmax_temperature)
        self.include_contact_map_weighting = bool(
            include_contact_map_weighting
        )
        self.contact_map_cutoff_angstrom = float(contact_map_cutoff_angstrom)
        self.contact_map_exclude_diagonal = bool(contact_map_exclude_diagonal)
        self.include_distogram_features = bool(include_distogram_features)
        self.distogram_fusion = str(distogram_fusion)
        self.include_esmc_role_fusion = bool(include_esmc_role_fusion)
        self.esmc_role_fusion_pooling = str(esmc_role_fusion_pooling)
        self.include_esmc_cross_fusion = bool(include_esmc_cross_fusion)
        self.use_modality_task_fusion_gates = bool(
            use_modality_task_fusion_gates
        )
        self.modality_task_fusion_gate_limit = float(
            modality_task_fusion_gate_limit
        )
        self.use_modality_task_residual_heads = bool(
            use_modality_task_residual_heads
        )
        self.modality_classification_residual_limit = (
            None
            if modality_classification_residual_limit is None
            else float(modality_classification_residual_limit)
        )
        self.trainable_modality_task_residual_heads = frozenset(
            selected_modality_task_residual_heads
        )
        valid_modalities = {"abag", "protein_peptide", "tcr_pmhc"}
        if trainable_modality_shared_adapters is None:
            selected_shared_adapters = valid_modalities
        else:
            selected_shared_adapters = {
                str(name) for name in trainable_modality_shared_adapters
            }
            unknown_adapters = selected_shared_adapters - valid_modalities
            if unknown_adapters:
                raise ValueError(
                    "unknown trainable modality shared adapters: "
                    f"{sorted(unknown_adapters)}"
                )
        if selected_shared_adapters and not use_modality_shared_representation_adapters:
            if trainable_modality_shared_adapters is not None:
                raise ValueError(
                    "trainable_modality_shared_adapters requires "
                    "use_modality_shared_representation_adapters=true"
                )
            selected_shared_adapters = set()
        self.use_modality_shared_representation_adapters = bool(
            use_modality_shared_representation_adapters
        )
        self.modality_shared_adapter_limit = float(modality_shared_adapter_limit)
        self.trainable_modality_shared_adapters = frozenset(
            selected_shared_adapters
        )
        if trainable_modality_task_adapters is None:
            selected_task_adapters = valid_modality_task_residual_heads
        else:
            selected_task_adapters = {
                str(name) for name in trainable_modality_task_adapters
            }
            unknown_task_adapters = (
                selected_task_adapters - valid_modality_task_residual_heads
            )
            if unknown_task_adapters:
                raise ValueError(
                    "unknown trainable modality/task adapters: "
                    f"{sorted(unknown_task_adapters)}"
                )
        if selected_task_adapters and not use_modality_task_representation_adapters:
            if trainable_modality_task_adapters is not None:
                raise ValueError(
                    "trainable_modality_task_adapters requires "
                    "use_modality_task_representation_adapters=true"
                )
            selected_task_adapters = set()
        self.use_modality_task_representation_adapters = bool(
            use_modality_task_representation_adapters
        )
        self.modality_task_adapter_limit = float(modality_task_adapter_limit)
        self.modality_task_adapter_limits = selected_task_adapter_limits
        self.trainable_modality_task_adapters = frozenset(
            selected_task_adapters
        )
        if trainable_modality_task_readout_experts is None:
            selected_readout_experts = valid_modality_task_residual_heads
        else:
            selected_readout_experts = {
                str(name) for name in trainable_modality_task_readout_experts
            }
            unknown_readout_experts = (
                selected_readout_experts - valid_modality_task_residual_heads
            )
            if unknown_readout_experts:
                raise ValueError(
                    "unknown modality/task readout experts: "
                    f"{sorted(unknown_readout_experts)}"
                )
        if selected_readout_experts and not use_modality_task_readout_experts:
            if trainable_modality_task_readout_experts is not None:
                raise ValueError(
                    "trainable_modality_task_readout_experts requires "
                    "use_modality_task_readout_experts=true"
                )
            selected_readout_experts = set()
        self.use_modality_task_readout_experts = bool(
            use_modality_task_readout_experts
        )
        self.modality_task_readout_expert_limit = float(
            modality_task_readout_expert_limit
        )
        self.trainable_modality_task_readout_experts = frozenset(
            selected_readout_experts
        )
        self.freeze_base_for_modality_residual_heads = bool(
            freeze_base_for_modality_residual_heads
        )
        self.trainable_base_prefixes = tuple(
            sorted({str(prefix).strip(".") for prefix in (trainable_base_prefixes or [])})
        )
        if self.trainable_base_prefixes and not self.freeze_base_for_modality_residual_heads:
            raise ValueError(
                "trainable_base_prefixes requires "
                "freeze_base_for_modality_residual_heads=true"
            )
        self.use_modality_regression_calibration = bool(
            use_modality_regression_calibration
        )
        self.modality_regression_calibration_log_scale_limit = float(
            modality_regression_calibration_log_scale_limit
        )
        self.use_source_nuisance_calibration = bool(
            use_source_nuisance_calibration
        )
        self.source_nuisance_log_scale_limit = float(
            source_nuisance_log_scale_limit
        )
        self.source_nuisance_bias_limit = float(source_nuisance_bias_limit)
        self.saved_pair_projection = nn.Sequential(
            nn.LayerNorm(input_pair_dim),
            nn.Linear(input_pair_dim, pair_dim),
        )
        self.single_to_pair = nn.Sequential(
            nn.LayerNorm(single_dim),
            nn.Linear(single_dim, pair_dim),
        )
        self.row_type = nn.Embedding(2, pair_dim)
        self.col_type = nn.Embedding(2, pair_dim)
        self.input_dropout = nn.Dropout(dropout)

        # This native, memory-efficient adapter is equivalent to projecting a
        # one-hot distogram, but avoids materializing B x N x N x num_bins.
        # The final zero initialization makes an enabled model start as the
        # exact non-geometric v1 baseline and learn geometry as a residual.
        if self.include_distogram_features:
            self.num_distogram_bins = int(num_distogram_bins)
            if self.distogram_fusion == "gated_add":
                self.distogram_embedding = nn.Embedding(
                    num_distogram_bins, distogram_hidden_dim
                )
                self.distogram_adapter = nn.Sequential(
                    nn.LayerNorm(distogram_hidden_dim),
                    nn.Linear(distogram_hidden_dim, pair_dim),
                    nn.SiLU(),
                    nn.Linear(pair_dim, pair_dim, bias=False),
                )
                nn.init.zeros_(self.distogram_adapter[-1].weight)
                self.distogram_gate_logits = nn.Parameter(
                    torch.full((pair_dim,), float(distogram_gate_init))
                )
            else:
                # PairwiseConditioning-style fusion implemented natively: the
                # current pair state and geometry are normalized jointly before
                # an MLP predicts a context-dependent residual update.
                conditioning_hidden_dim = (
                    pair_dim * distogram_conditioning_expansion_ratio
                )
                self.distogram_embedding = nn.Embedding(
                    num_distogram_bins, pair_dim
                )
                self.distogram_pairwise_conditioner = nn.Sequential(
                    nn.LayerNorm(2 * pair_dim),
                    nn.Linear(2 * pair_dim, conditioning_hidden_dim),
                    nn.SiLU(),
                    nn.Linear(conditioning_hidden_dim, pair_dim, bias=False),
                )
                # Preserve the exact v1 baseline at initialization. The final
                # projection receives gradients immediately and then unlocks
                # the preceding conditioning layers on subsequent steps.
                nn.init.zeros_(self.distogram_pairwise_conditioner[-1].weight)
            boundaries = torch.linspace(
                min_dist_angstrom,
                max_dist_angstrom,
                num_distogram_bins - 1,
            )
            self.register_buffer(
                "distogram_boundaries", boundaries, persistent=True
            )

        if num_pair_blocks:
            from transformers.models.esmfold2.modeling_esmfold2_common import (
                PairUpdateBlock,
            )

            self.pair_blocks = nn.ModuleList(
                [
                    PairUpdateBlock(
                        d_pair=pair_dim, expansion_ratio=expansion_ratio
                    )
                    for _ in range(num_pair_blocks)
                ]
            )
        else:
            self.pair_blocks = nn.ModuleList()

        if self.pair_pooling_strategy == "entmax15":
            # Direction-specific score vectors preserve P->L and L->P as
            # distinct readout channels. Zero initialization makes each branch
            # start as uniform pooling and lets sparsity emerge from training.
            self.entmax_pool_scorers = nn.ModuleDict(
                {
                    region: nn.Linear(pair_dim, 1, bias=False)
                    for region in ("pl", "lp", "ll")
                }
            )
            for scorer in self.entmax_pool_scorers.values():
                nn.init.zeros_(scorer.weight)
        elif self.pair_pooling_strategy == "hybrid_mean_entmax15":
            # Retain stable global means while replacing the legacy cross max
            # with learned sparse context and adding an LL sparse complement.
            self.entmax_pool_scorers = nn.ModuleDict(
                {
                    region: nn.Linear(pair_dim, 1, bias=False)
                    for region in ("cross", "ll")
                }
            )
            for scorer in self.entmax_pool_scorers.values():
                nn.init.zeros_(scorer.weight)

        if self.pair_pooling_strategy == "hybrid_mean_entmax15":
            pooled_branches = 4
        else:
            pooled_branches = 3
        pooled_dim = (pooled_branches + int(include_pp_pool)) * pair_dim
        if self.pair_pooling_strategy == "legacy_mean_max":
            pooled_dim += int(include_ll_max_pool) * pair_dim
        self.readout = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, pair_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        if self.use_modality_task_readout_experts:
            # Hard routing uses modality/task metadata already available at
            # inference.  Each expert sees the uncompressed pooled pair
            # representation, so it can recover route-specific information
            # that a shared readout may otherwise discard.  Zero-initializing
            # the final projection preserves the loaded donor exactly.
            self.modality_task_readout_experts = nn.ModuleDict(
                {
                    f"{modality}_{task}": nn.Sequential(
                        nn.LayerNorm(pooled_dim),
                        nn.Linear(
                            pooled_dim,
                            modality_task_readout_expert_hidden_dim,
                        ),
                        nn.SiLU(),
                        nn.Dropout(dropout),
                        nn.Linear(
                            modality_task_readout_expert_hidden_dim,
                            pair_dim,
                            bias=False,
                        ),
                    )
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                    for task in ("regression", "classification")
                }
            )
            for name, expert in self.modality_task_readout_experts.items():
                nn.init.zeros_(expert[-1].weight)
                if name not in self.trainable_modality_task_readout_experts:
                    expert.requires_grad_(False)
        self.regression_head = nn.Linear(pair_dim, 1)
        self.classification_head = nn.Linear(pair_dim, 1)
        if self.include_esmc_role_fusion:
            self.esmc_role_fusion = _RoleAwareESMCFusion(
                single_dim=single_dim,
                pair_dim=pair_dim,
                hidden_dim=esmc_role_fusion_hidden_dim,
                pooling=self.esmc_role_fusion_pooling,
                dropout=(
                    dropout
                    if esmc_role_fusion_dropout is None
                    else float(esmc_role_fusion_dropout)
                ),
                residual_limit=esmc_role_fusion_limit,
            )
        if self.include_esmc_cross_fusion:
            self.esmc_cross_fusion = _CrossAttentiveESMCFusion(
                single_dim=single_dim,
                pair_dim=pair_dim,
                hidden_dim=esmc_cross_fusion_hidden_dim,
                dropout=(
                    dropout
                    if esmc_cross_fusion_dropout is None
                    else float(esmc_cross_fusion_dropout)
                ),
                residual_limit=esmc_cross_fusion_limit,
                attention_temperature=(
                    esmc_cross_fusion_attention_temperature
                ),
            )
        if self.use_modality_task_fusion_gates:
            # A metadata-defined six-way router is sufficient here: modality
            # and task are known at inference time, so a learned soft router
            # would add ambiguity without adding information.  The scale is
            # ``1 + limit*tanh(delta)`` and every delta starts at zero. Thus a
            # newly added router reproduces its donor checkpoint exactly.
            routes = (
                "abag_regression",
                "abag_classification",
                "protein_peptide_regression",
                "protein_peptide_classification",
                "tcr_pmhc_regression",
                "tcr_pmhc_classification",
            )
            if self.include_esmc_cross_fusion:
                self.esmc_cross_route_gate_delta = nn.ParameterDict(
                    {route: nn.Parameter(torch.zeros(())) for route in routes}
                )
            if self.include_distogram_features:
                self.distogram_route_gate_delta = nn.ParameterDict(
                    {route: nn.Parameter(torch.zeros(())) for route in routes}
                )
        if self.use_modality_shared_representation_adapters:
            # A small modality-level representation adapter is shared by the
            # regression and classification heads.  It is the deliberately
            # minimal escape hatch from scalar output adaptation: regression
            # supervision can teach a reusable modality representation, while
            # zero initialization preserves the exact loaded model initially.
            self.modality_shared_representation_adapters = nn.ModuleDict(
                {
                    modality: nn.Sequential(
                        nn.LayerNorm(pair_dim),
                        nn.Linear(pair_dim, modality_shared_adapter_hidden_dim),
                        nn.SiLU(),
                        nn.Dropout(dropout),
                        nn.Linear(
                            modality_shared_adapter_hidden_dim,
                            pair_dim,
                            bias=False,
                        ),
                    )
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                }
            )
            for name, adapter in self.modality_shared_representation_adapters.items():
                nn.init.zeros_(adapter[-1].weight)
                if name not in self.trainable_modality_shared_adapters:
                    adapter.requires_grad_(False)
        if self.use_modality_task_representation_adapters:
            self.modality_task_representation_adapters = nn.ModuleDict(
                {
                    f"{modality}_{task}": nn.Sequential(
                        nn.LayerNorm(pair_dim),
                        nn.Linear(pair_dim, modality_task_adapter_hidden_dim),
                        nn.SiLU(),
                        nn.Dropout(dropout),
                        nn.Linear(
                            modality_task_adapter_hidden_dim,
                            pair_dim,
                            bias=False,
                        ),
                    )
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                    for task in ("regression", "classification")
                }
            )
            for name, adapter in self.modality_task_representation_adapters.items():
                nn.init.zeros_(adapter[-1].weight)
                if name not in self.trainable_modality_task_adapters:
                    adapter.requires_grad_(False)
        if self.use_modality_task_residual_heads:
            # Modality is known metadata, so a sparse learned router is
            # unnecessary.  Six small, independent residual heads prevent one
            # PP modality/task from directly overwriting another.  Their final
            # layers are zero initialized, making the initial prediction
            # exactly equal to the loaded PL model.
            self.modality_task_residual_heads = nn.ModuleDict(
                {
                    f"{modality}_{task}": nn.Sequential(
                        nn.LayerNorm(pair_dim),
                        nn.Linear(pair_dim, modality_task_residual_hidden_dim),
                        nn.SiLU(),
                        nn.Dropout(dropout),
                        nn.Linear(modality_task_residual_hidden_dim, 1),
                    )
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                    for task in ("regression", "classification")
                }
            )
            for head in self.modality_task_residual_heads.values():
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
            for name, head in self.modality_task_residual_heads.items():
                if name not in self.trainable_modality_task_residual_heads:
                    head.requires_grad_(False)
        if self.use_modality_regression_calibration:
            # One positive affine map per inference-available modality.  The
            # absolute objective sees a detached biological rank score, so it
            # can learn units/offset without changing within-modality order.
            # Zero initialization is the exact identity map.
            self.modality_regression_calibration_log_scale = nn.ParameterDict(
                {
                    modality: nn.Parameter(torch.zeros(()))
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                }
            )
            self.modality_regression_calibration_bias = nn.ParameterDict(
                {
                    modality: nn.Parameter(torch.zeros(()))
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                }
            )
        if self.use_source_nuisance_calibration:
            # These parameters only calibrate the training objective. The
            # public ``regression`` and ``classification_logit`` outputs stay
            # source agnostic and are therefore valid for unseen sources.
            self.source_nuisance_log_scale = nn.Embedding(
                source_nuisance_num_sources, 1
            )
            self.source_nuisance_regression_bias = nn.Embedding(
                source_nuisance_num_sources, 1
            )
            self.source_nuisance_classification_bias = nn.Embedding(
                source_nuisance_num_sources, 1
            )
            nn.init.zeros_(self.source_nuisance_log_scale.weight)
            nn.init.zeros_(self.source_nuisance_regression_bias.weight)
            nn.init.zeros_(self.source_nuisance_classification_bias.weight)
        if self.freeze_base_for_modality_residual_heads:
            available_parameter_names = tuple(
                name for name, _ in self.named_parameters()
            )
            unmatched_prefixes = [
                prefix
                for prefix in self.trainable_base_prefixes
                if not any(
                    name == prefix or name.startswith(prefix + ".")
                    for name in available_parameter_names
                )
            ]
            if unmatched_prefixes:
                raise ValueError(
                    "trainable_base_prefixes do not match model parameters: "
                    f"{unmatched_prefixes}"
                )
            for name, parameter in self.named_parameters():
                if name.startswith("modality_task_residual_heads."):
                    residual_head = name.split(".", 2)[1]
                    trainable = (
                        residual_head
                        in self.trainable_modality_task_residual_heads
                    )
                elif name.startswith("modality_shared_representation_adapters."):
                    adapter_name = name.split(".", 2)[1]
                    trainable = (
                        adapter_name in self.trainable_modality_shared_adapters
                    )
                elif name.startswith("modality_task_representation_adapters."):
                    adapter_name = name.split(".", 2)[1]
                    trainable = adapter_name in self.trainable_modality_task_adapters
                elif name.startswith("modality_task_readout_experts."):
                    expert_name = name.split(".", 2)[1]
                    trainable = (
                        expert_name
                        in self.trainable_modality_task_readout_experts
                    )
                else:
                    trainable = (
                        name.startswith("modality_regression_calibration_")
                        or name.startswith("source_nuisance_")
                        or any(
                            name == prefix or name.startswith(prefix + ".")
                            for prefix in self.trainable_base_prefixes
                        )
                    )
                parameter.requires_grad_(trainable)
            # The constructor starts in training mode; immediately enforce the
            # frozen-base dropout/normalization contract as well.
            self.train(True)

    def train(self, mode: bool = True) -> "AffinityPairModel":
        super().train(mode)
        if self.freeze_base_for_modality_residual_heads and mode:
            for name, module in self.named_children():
                if name not in {
                    "modality_task_residual_heads",
                    "modality_shared_representation_adapters",
                    "modality_task_representation_adapters",
                    "modality_task_readout_experts",
                    "modality_regression_calibration_log_scale",
                    "modality_regression_calibration_bias",
                    "source_nuisance_log_scale",
                    "source_nuisance_regression_bias",
                    "source_nuisance_classification_bias",
                }:
                    module.eval()
            # ``requires_grad=False`` does not disable Dropout.  Keeping every
            # frozen expert in train mode therefore made a nominally frozen
            # prediction stochastic whenever only a subset of modality/task
            # heads or adapters was selected.  Route train/eval mode with the
            # same allow-lists used for gradients so frozen experts are exact,
            # deterministic anchors during selective fine-tuning.
            for name, head in self.modality_task_residual_heads.items():
                head.train(name in self.trainable_modality_task_residual_heads)
            if self.use_modality_shared_representation_adapters:
                for name, adapter in (
                    self.modality_shared_representation_adapters.items()
                ):
                    adapter.train(name in self.trainable_modality_shared_adapters)
            if self.use_modality_task_representation_adapters:
                for name, adapter in (
                    self.modality_task_representation_adapters.items()
                ):
                    adapter.train(name in self.trainable_modality_task_adapters)
            if self.use_modality_task_readout_experts:
                for name, expert in self.modality_task_readout_experts.items():
                    expert.train(
                        name in self.trainable_modality_task_readout_experts
                    )
            # Re-enable stochastic/training behavior only inside explicitly
            # unfrozen base modules.  A path such as ``pair_blocks.1`` keeps
            # the preceding frozen block deterministic while adapting the
            # final interaction block.
            modules = dict(self.named_modules())
            for prefix in self.trainable_base_prefixes:
                # ``trainable_base_prefixes`` may identify either a module or
                # an exact standalone parameter (for example the learnable
                # distogram gate logits). Parameters already have the correct
                # ``requires_grad`` state and do not expose train/eval mode.
                module = modules.get(prefix)
                if module is not None:
                    module.train(True)
        return self

    def _distogram_bins(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Discretize CIF token distances using stable fp32 boundaries."""
        with torch.autocast(device_type=coordinates.device.type, enabled=False):
            distances = torch.cdist(coordinates.float(), coordinates.float())
            return torch.bucketize(distances, self.distogram_boundaries)

    def _modality_task_fusion_scale(
        self,
        batch: dict[str, Any],
        gate_delta: nn.ParameterDict,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if "modality_index" not in batch or "is_regression" not in batch:
            raise ValueError(
                "modality/task fusion gates require modality_index and "
                "is_regression"
            )
        modality_index = batch["modality_index"].long()
        is_regression = batch["is_regression"].bool()
        if modality_index.ndim != 1 or modality_index.shape != is_regression.shape:
            raise ValueError(
                "modality_index and is_regression must have one value per case"
            )
        if bool(((modality_index < 0) | (modality_index >= 3)).any()):
            raise ValueError("modality/task fusion gates received unknown modality")
        route_order = (
            "abag_regression",
            "abag_classification",
            "protein_peptide_regression",
            "protein_peptide_classification",
            "tcr_pmhc_regression",
            "tcr_pmhc_classification",
        )
        deltas = torch.stack([gate_delta[name] for name in route_order])
        route_index = 2 * modality_index + (~is_regression).long()
        selected = deltas[route_index].to(dtype=reference.dtype)
        return 1.0 + self.modality_task_fusion_gate_limit * torch.tanh(
            selected
        )

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        saved_pair = batch["saved_pair"]
        pair_mask = batch["pair_mask"].bool()
        protein_mask = batch["protein_mask"].bool()
        node_mask = batch["node_mask"].bool()
        ligand_mask = node_mask & ~protein_mask

        pair = self.saved_pair_projection(saved_pair)
        single_pair = self.single_to_pair(batch["protein_single"])
        protein_pair = single_pair.unsqueeze(2) + single_pair.unsqueeze(1)
        pp_mask = protein_mask.unsqueeze(2) & protein_mask.unsqueeze(1)
        pair = torch.where(pp_mask.unsqueeze(-1), protein_pair, pair)
        if self.include_partner_single_features:
            if "single_mask" not in batch:
                raise ValueError(
                    "include_partner_single_features=true requires single_mask; "
                    "regenerate the PP affinity index and binder ESMC features"
                )
            single_mask = batch["single_mask"].bool()
            if bool((protein_mask & ~single_mask).any()):
                raise ValueError("receptor nodes are missing ESMC single features")
            polymer_pair_mask = single_mask.unsqueeze(2) & single_mask.unsqueeze(1)
            partner_pair_mask = polymer_pair_mask & ~pp_mask
            # Preserve the PL checkpoint's receptor-receptor replacement while
            # supplying a parameter-compatible residual for receptor-partner
            # and partner-partner polymer cells. No new learned parameters are
            # introduced, so PL EMA checkpoints remain strictly loadable.
            pair = pair + protein_pair * partner_pair_mask.unsqueeze(-1).to(
                pair.dtype
            )

        node_type = ligand_mask.to(torch.long)
        pair = (
            pair
            + self.row_type(node_type).unsqueeze(2)
            + self.col_type(node_type).unsqueeze(1)
        )
        distogram_gate_mean = pair.new_zeros(())
        distogram_residual_rms = pair.new_zeros(())
        distogram_route_gate_scale_mean = pair.new_ones(())
        if self.include_distogram_features:
            if "token_coordinates" not in batch:
                raise ValueError(
                    "include_distogram_features=true requires CIF "
                    "token_coordinates; set data.include_token_coordinates=true"
                )
            distogram_bins = self._distogram_bins(batch["token_coordinates"])
            if self.distogram_fusion == "gated_add":
                distogram_features = self.distogram_adapter(
                    self.distogram_embedding(distogram_bins)
                )
                distogram_gate = torch.sigmoid(self.distogram_gate_logits)
                distogram_residual = distogram_features * distogram_gate.view(
                    1, 1, 1, -1
                )
                distogram_gate_mean = distogram_gate.mean()
            else:
                distogram_features = self.distogram_embedding(distogram_bins)
                conditioning_input = torch.cat(
                    (pair, distogram_features), dim=-1
                )
                distogram_residual = self.distogram_pairwise_conditioner(
                    conditioning_input
                )
            if self.use_modality_task_fusion_gates:
                route_scale = self._modality_task_fusion_scale(
                    batch, self.distogram_route_gate_delta, pair
                )
                distogram_residual = distogram_residual * route_scale[
                    :, None, None, None
                ]
                distogram_route_gate_scale_mean = route_scale.mean()
            pair = pair + distogram_residual
            # Diagnose the first local case only. Computing fp32 RMS over the
            # full 4x8 tensor would create a large temporary allocation and
            # distort the H200 peak-memory measurement.
            with torch.no_grad():
                sampled_residual = distogram_residual.detach()[0][pair_mask[0]]
                distogram_residual_rms = (
                    sampled_residual.float().square().mean().sqrt()
                )
        pair = self.input_dropout(pair) * pair_mask.unsqueeze(-1).to(pair.dtype)
        contact_map_fraction = pair.new_zeros(())
        contact_map = None
        if self.include_contact_map_weighting:
            if "token_coordinates" not in batch:
                raise ValueError(
                    "include_contact_map_weighting=true requires CIF "
                    "token_coordinates; set data.include_token_coordinates=true"
                )
            contact_map = _binary_contact_map(
                batch["token_coordinates"],
                pair_mask,
                self.contact_map_cutoff_angstrom,
                exclude_diagonal=self.contact_map_exclude_diagonal,
            )
            # Requested fixed contact amplification: z <- z + m*z. Contacts
            # are binary, so contacted pair cells are doubled exactly.
            pair = pair + contact_map.unsqueeze(-1).to(pair.dtype) * pair
        pair_block_mask = pair_mask
        pp_update_keep_fraction = pair.new_ones(())
        if getattr(self, "interface_only_pair_blocks", False):
            # ``interface_gated_v1`` keeps the shared pair trunk strictly on
            # the bipartite A<->B interface.  Intra-entity information is
            # supplied by that architecture's explicit EntityContext paths.
            # The flag does not exist on historical models, so every v1
            # checkpoint retains its byte-for-byte forward path.
            cross_interface = (
                protein_mask.unsqueeze(2) & ligand_mask.unsqueeze(1)
            ) | (
                ligand_mask.unsqueeze(2) & protein_mask.unsqueeze(1)
            )
            pair_block_mask = pair_block_mask & cross_interface
            pair = pair * pair_block_mask.unsqueeze(-1).to(pair.dtype)
        elif self.exclude_pp_from_pair_blocks:
            if self.pp_pair_block_context_tasks:
                if "modality_index" not in batch or "is_regression" not in batch:
                    raise ValueError(
                        "task-conditional PP pair-block context requires "
                        "modality_index and is_regression"
                    )
                modality_index = batch["modality_index"].long()
                is_regression = batch["is_regression"].bool()
                if modality_index.shape != is_regression.shape:
                    raise ValueError(
                        "modality_index and is_regression must have one value "
                        "per case"
                    )
                allow_pp_context = torch.zeros_like(is_regression)
                modality_names = ("abag", "protein_peptide", "tcr_pmhc")
                for index, modality in enumerate(modality_names):
                    for task, task_mask in (
                        ("regression", is_regression),
                        ("classification", ~is_regression),
                    ):
                        if (
                            f"{modality}_{task}"
                            in self.pp_pair_block_context_tasks
                        ):
                            allow_pp_context = allow_pp_context | (
                                (modality_index == index) & task_mask
                            )
                pair_block_mask = pair_block_mask & (
                    ~pp_mask | allow_pp_context[:, None, None]
                )
            else:
                pair_block_mask = pair_block_mask & ~pp_mask
            # The ESMC single representation is injected only into PP. Zero it
            # for cases where PP is excluded before the first block so a block
            # implementation cannot consume masked values through an internal
            # residual or triangle path. Allow-listed modality/tasks retain PP.
            pair = pair * pair_block_mask.unsqueeze(-1).to(pair.dtype)
        elif self.pp_update_group_dropout > 0.0:
            pp_scale, pp_update_keep_fraction = _group_dropout_scale(
                batch.get("loss_group_index"),
                pair.shape[0],
                self.pp_update_group_dropout,
                training=self.training,
                reference=pair,
            )
            keep_pp = pp_scale > 0.0
            pair_block_mask = pair_block_mask & (
                ~pp_mask | keep_pp[:, None, None]
            )
            pair = torch.where(
                pp_mask.unsqueeze(-1),
                pair * pp_scale[:, None, None, None],
                pair,
            )
        if contact_map is not None:
            active_contacts = contact_map & pair_block_mask
            contact_denominator_mask = (
                _without_diagonal(pair_block_mask)
                if self.contact_map_exclude_diagonal
                else pair_block_mask
            )
            contact_map_fraction = active_contacts.sum().to(pair.dtype) / (
                contact_denominator_mask.sum().clamp_min(1).to(pair.dtype)
            )
        for block_index, block in enumerate(self.pair_blocks):
            if (
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                # Pair activations dominate memory at 256 x 256 x pair_dim.
                # Non-reentrant checkpointing supports the block's keyword mask
                # and preserves dropout RNG while recomputing during backward.
                # A no-grad stochastic consistency teacher has no backward graph
                # to recompute and must use the ordinary forward path.
                pair = checkpoint(
                    block,
                    pair,
                    pair_attention_mask=pair_block_mask,
                    use_reentrant=False,
                )
            else:
                pair = block(pair, pair_attention_mask=pair_block_mask)
            pair = self._after_pair_block(
                pair, pair_block_mask, block_index
            )
            pair = pair * pair_block_mask.unsqueeze(-1).to(pair.dtype)

        pl = protein_mask.unsqueeze(2) & ligand_mask.unsqueeze(1)
        lp = ligand_mask.unsqueeze(2) & protein_mask.unsqueeze(1)
        cross = pl | lp
        ll = ligand_mask.unsqueeze(2) & ligand_mask.unsqueeze(1)
        ll_pool_mask = (
            _without_diagonal(ll)
            if self.exclude_ll_diagonal_from_pooling
            else ll
        )
        entmax_pl_support_fraction = pair.new_zeros(())
        entmax_lp_support_fraction = pair.new_zeros(())
        entmax_ll_support_fraction = pair.new_zeros(())
        entmax_cross_support_fraction = pair.new_zeros(())
        if self.pair_pooling_strategy == "interface_cross_symmetric":
            # Private Stage-1 donor strategy.  P->L and L->P are summarized
            # independently with the same statistics, then combined only
            # through commutative operations.  Consequently the readout is
            # invariant to exchanging the two directed interface views while
            # retaining their agreement, discrepancy, and interaction.
            pl_summary = torch.cat(
                (_masked_mean(pair, pl), _masked_max(pair, pl)), dim=-1
            )
            lp_summary = torch.cat(
                (_masked_mean(pair, lp), _masked_max(pair, lp)), dim=-1
            )
            pooled_parts = [
                0.5 * (pl_summary + lp_summary),
                (pl_summary - lp_summary).abs(),
                pl_summary * lp_summary,
            ]
        elif self.pair_pooling_strategy == "interface_cross_only":
            # This private strategy is selected only by
            # ``InterfaceGatedAffinityModel`` after construction.  It is not
            # accepted by the v1 constructor and therefore cannot silently
            # alter an existing pairupdate_v1 experiment.
            pooled_parts = [
                _masked_mean(pair, cross),
                _masked_max(pair, cross),
            ]
        elif self.pair_pooling_strategy == "entmax15":
            pl_pool, entmax_pl_support_fraction = _masked_entmax15_pool(
                pair,
                pl,
                self.entmax_pool_scorers["pl"](pair).squeeze(-1),
                temperature=self.entmax_temperature,
            )
            lp_pool, entmax_lp_support_fraction = _masked_entmax15_pool(
                pair,
                lp,
                self.entmax_pool_scorers["lp"](pair).squeeze(-1),
                temperature=self.entmax_temperature,
            )
            ll_pool, entmax_ll_support_fraction = _masked_entmax15_pool(
                pair,
                ll_pool_mask,
                self.entmax_pool_scorers["ll"](pair).squeeze(-1),
                temperature=self.entmax_temperature,
            )
            pooled_parts = [pl_pool, lp_pool, ll_pool]
        elif self.pair_pooling_strategy == "hybrid_mean_entmax15":
            cross_entmax_pool, entmax_cross_support_fraction = (
                _masked_entmax15_pool(
                    pair,
                    cross,
                    self.entmax_pool_scorers["cross"](pair).squeeze(-1),
                    temperature=self.entmax_temperature,
                )
            )
            ll_entmax_pool, entmax_ll_support_fraction = (
                _masked_entmax15_pool(
                    pair,
                    ll_pool_mask,
                    self.entmax_pool_scorers["ll"](pair).squeeze(-1),
                    temperature=self.entmax_temperature,
                )
            )
            pooled_parts = [
                _masked_mean(pair, cross),
                cross_entmax_pool,
                _masked_mean(pair, ll_pool_mask),
                ll_entmax_pool,
            ]
        else:
            pooled_parts = [
                _masked_mean(pair, cross),
                _masked_max(pair, cross),
                _masked_mean(pair, ll_pool_mask),
            ]
            if self.include_ll_max_pool:
                pooled_parts.append(_masked_max(pair, ll_pool_mask))
        pp_pool_keep_fraction = pair.new_zeros(())
        if self.include_pp_pool:
            pp_pool_mask = (
                _without_diagonal(pp_mask)
                if self.exclude_pp_diagonal_from_pooling
                else pp_mask
            )
            pp_pool, pp_pool_keep_fraction = _group_dropout(
                _masked_mean(pair, pp_pool_mask),
                batch.get("loss_group_index"),
                self.pp_pool_group_dropout,
                training=self.training,
            )
            pooled_parts.append(pp_pool)
        pooled = torch.cat(pooled_parts, dim=-1)
        representation = self.readout(pooled)
        if self.use_modality_task_readout_experts:
            if "modality_index" not in batch or "is_regression" not in batch:
                raise ValueError(
                    "modality/task readout experts require modality_index and "
                    "is_regression"
                )
            readout_modality_index = batch["modality_index"].long()
            if bool(
                ((readout_modality_index < 0) | (readout_modality_index >= 3)).any()
            ):
                raise ValueError(
                    "modality/task readout experts support only abag, "
                    "protein_peptide, and tcr_pmhc"
                )
            regression_experts = torch.stack(
                [
                    self.modality_task_readout_experts[
                        f"{modality}_regression"
                    ](pooled)
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                dim=1,
            )
            classification_experts = torch.stack(
                [
                    self.modality_task_readout_experts[
                        f"{modality}_classification"
                    ](pooled)
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                dim=1,
            )
            gather_index = readout_modality_index[:, None, None].expand(
                -1, 1, representation.shape[-1]
            )
            regression_expert = regression_experts.gather(
                1, gather_index
            ).squeeze(1)
            classification_expert = classification_experts.gather(
                1, gather_index
            ).squeeze(1)
            selected_readout_expert = torch.where(
                batch["is_regression"].bool()[:, None],
                regression_expert,
                classification_expert,
            )
            limit = self.modality_task_readout_expert_limit
            selected_readout_expert = limit * torch.tanh(
                selected_readout_expert / limit
            )
            representation = representation + selected_readout_expert
        esmc_role_fusion_rms = representation.new_zeros(())
        esmc_role_fusion_mean_square = representation.new_zeros(())
        esmc_role_receptor_tokens_mean = representation.new_zeros(())
        esmc_role_partner_tokens_mean = representation.new_zeros(())
        esmc_cross_route_gate_scale_mean = representation.new_ones(())
        if self.include_esmc_role_fusion:
            if "single_mask" not in batch:
                raise ValueError(
                    "include_esmc_role_fusion=true requires single_mask"
                )
            single_mask = batch["single_mask"].bool()
            receptor_single_mask = protein_mask & single_mask
            partner_single_mask = ligand_mask & single_mask
            esmc_role_residual = self.esmc_role_fusion(
                batch["protein_single"],
                receptor_single_mask,
                partner_single_mask,
            )
            representation = representation + esmc_role_residual
            esmc_role_fusion_mean_square = (
                esmc_role_residual.float().square().mean()
            )
            # RMS is a detached diagnostic. Its derivative is undefined at
            # the exact zero residual produced by the zero-initialized fusion
            # projection, so optimization uses the mean square above.
            esmc_role_fusion_rms = (
                esmc_role_fusion_mean_square.detach().sqrt()
            )
            esmc_role_receptor_tokens_mean = (
                receptor_single_mask.sum(dim=1).float().mean()
            )
            esmc_role_partner_tokens_mean = (
                partner_single_mask.sum(dim=1).float().mean()
            )
        # The already-trained path (pair trunk plus an optional role-fusion
        # module restored from the parent checkpoint) is the reference for
        # residual-only classification losses.  A newly enabled cross-fusion
        # branch must be applied *after* this snapshot; otherwise subtracting
        # the reference logit would cancel its contribution and the branch
        # would receive no source-ranking gradient.
        base_classification_representation = representation
        if self.include_esmc_cross_fusion:
            if "single_mask" not in batch:
                raise ValueError(
                    "include_esmc_cross_fusion=true requires single_mask"
                )
            single_mask = batch["single_mask"].bool()
            receptor_single_mask = protein_mask & single_mask
            partner_single_mask = ligand_mask & single_mask
            esmc_cross_residual = self.esmc_cross_fusion(
                batch["protein_single"],
                receptor_single_mask,
                partner_single_mask,
            )
            if self.use_modality_task_fusion_gates:
                route_scale = self._modality_task_fusion_scale(
                    batch, self.esmc_cross_route_gate_delta, representation
                )
                esmc_cross_residual = esmc_cross_residual * route_scale[:, None]
                esmc_cross_route_gate_scale_mean = route_scale.mean()
            representation = representation + esmc_cross_residual
            # Reuse the established sequence-fusion diagnostics and anchor.
            # When both role pooling and cross attention are active, the
            # anchor is the sum of their mean-square residuals.
            cross_mean_square = esmc_cross_residual.float().square().mean()
            esmc_role_fusion_mean_square = (
                esmc_role_fusion_mean_square + cross_mean_square
            )
            esmc_role_fusion_rms = (
                esmc_role_fusion_mean_square.detach().sqrt()
            )
            esmc_role_receptor_tokens_mean = (
                receptor_single_mask.sum(dim=1).float().mean()
            )
            esmc_role_partner_tokens_mean = (
                partner_single_mask.sum(dim=1).float().mean()
            )
        # Frozen-path reference used only by adaptation diagnostics/losses.
        # It makes residual-only ranking include the new cross-fusion branch,
        # representation adapters, and scalar residual head while remaining
        # exactly zero at initialization.
        base_classification_logit_for_adaptation = self.classification_head(
            base_classification_representation
        ).squeeze(-1)
        modality_shared_adapter_rms = representation.new_zeros(())
        shared_adapter_trainable_mask = torch.zeros(
            representation.shape[0],
            device=representation.device,
            dtype=torch.bool,
        )
        if self.use_modality_shared_representation_adapters:
            if "modality_index" not in batch:
                raise ValueError(
                    "modality shared adapters require batch modality_index"
                )
            shared_modality_index = batch["modality_index"].long()
            if bool(
                ((shared_modality_index < 0) | (shared_modality_index >= 3)).any()
            ):
                raise ValueError(
                    "modality shared adapters support only abag, "
                    "protein_peptide, and tcr_pmhc"
                )
            adapter_by_modality = torch.stack(
                [
                    self.modality_shared_representation_adapters[modality](
                        representation
                    )
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                dim=1,
            )
            adapter_by_modality = self.modality_shared_adapter_limit * torch.tanh(
                adapter_by_modality / self.modality_shared_adapter_limit
            )
            selected_shared_adapter = adapter_by_modality.gather(
                1,
                shared_modality_index[:, None, None].expand(
                    -1, 1, representation.shape[-1]
                ),
            ).squeeze(1)
            representation = representation + selected_shared_adapter
            shared_trainable = torch.tensor(
                [
                    modality in self.trainable_modality_shared_adapters
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                device=shared_modality_index.device,
                dtype=torch.bool,
            )[shared_modality_index]
            shared_adapter_trainable_mask = shared_trainable
            modality_shared_adapter_rms = (
                selected_shared_adapter[shared_trainable]
                .float()
                .square()
                .mean()
                .sqrt()
                if bool(shared_trainable.any())
                else representation.new_zeros(())
            )
        regression_representation = representation
        classification_representation = representation
        modality_task_adapter_rms = representation.new_zeros(())
        task_adapter_trainable_mask = torch.zeros(
            representation.shape[0],
            device=representation.device,
            dtype=torch.bool,
        )
        if self.use_modality_task_representation_adapters:
            if "modality_index" not in batch:
                raise ValueError(
                    "modality/task adapters require batch modality_index"
                )
            task_modality_index = batch["modality_index"].long()
            if bool(((task_modality_index < 0) | (task_modality_index >= 3)).any()):
                raise ValueError(
                    "modality/task adapters support only abag, "
                    "protein_peptide, and tcr_pmhc"
                )
            regression_adapters = torch.stack(
                [
                    self.modality_task_representation_adapters[
                        f"{modality}_regression"
                    ](representation)
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                dim=1,
            )
            classification_adapters = torch.stack(
                [
                    self.modality_task_representation_adapters[
                        f"{modality}_classification"
                    ](representation)
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                dim=1,
            )
            regression_adapter_limits = representation.new_tensor(
                [
                    self.modality_task_adapter_limits.get(
                        f"{modality}_regression",
                        self.modality_task_adapter_limit,
                    )
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ]
            ).view(1, 3, 1)
            classification_adapter_limits = representation.new_tensor(
                [
                    self.modality_task_adapter_limits.get(
                        f"{modality}_classification",
                        self.modality_task_adapter_limit,
                    )
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ]
            ).view(1, 3, 1)
            regression_adapters = regression_adapter_limits * torch.tanh(
                regression_adapters / regression_adapter_limits
            )
            classification_adapters = classification_adapter_limits * torch.tanh(
                classification_adapters / classification_adapter_limits
            )
            gather_index = task_modality_index[:, None, None].expand(
                -1, 1, representation.shape[-1]
            )
            selected_regression_adapter = regression_adapters.gather(
                1, gather_index
            ).squeeze(1)
            selected_classification_adapter = classification_adapters.gather(
                1, gather_index
            ).squeeze(1)
            regression_representation = (
                representation + selected_regression_adapter
            )
            classification_representation = (
                representation + selected_classification_adapter
            )
            regression_adapter_trainable = torch.tensor(
                [
                    f"{modality}_regression"
                    in self.trainable_modality_task_adapters
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                device=task_modality_index.device,
                dtype=torch.bool,
            )[task_modality_index]
            classification_adapter_trainable = torch.tensor(
                [
                    f"{modality}_classification"
                    in self.trainable_modality_task_adapters
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                device=task_modality_index.device,
                dtype=torch.bool,
            )[task_modality_index]
            task_adapter_trainable_mask = torch.where(
                batch["is_regression"].bool(),
                regression_adapter_trainable,
                classification_adapter_trainable,
            )
            active_task_adapter = torch.where(
                batch["is_regression"].bool()[:, None],
                selected_regression_adapter,
                selected_classification_adapter,
            )
            modality_task_adapter_rms = (
                active_task_adapter[task_adapter_trainable_mask]
                .float()
                .square()
                .mean()
                .sqrt()
                if bool(task_adapter_trainable_mask.any())
                else representation.new_zeros(())
            )
        regression = self.regression_head(regression_representation).squeeze(-1)
        classification_logit = self.classification_head(
            classification_representation
        ).squeeze(-1)
        modality_residual_rms = representation.new_zeros(())
        # Expose the per-case residuals separately from the final prediction.
        # This lets selective PP fine-tuning apply an output-space trust
        # region around the frozen PL model.  A parameter-space weight decay
        # is not equivalent: it constrains MLP weights, not how far their
        # predictions move on the current examples.
        selected_regression = regression.new_zeros(regression.shape)
        selected_classification = classification_logit.new_zeros(
            classification_logit.shape
        )
        modality_residual_trainable_mask = torch.zeros_like(
            regression, dtype=torch.bool
        )
        if self.use_modality_task_residual_heads:
            if "modality_index" not in batch:
                raise ValueError(
                    "modality residual heads require batch modality_index"
                )
            modality_index = batch["modality_index"].long()
            if bool(((modality_index < 0) | (modality_index >= 3)).any()):
                raise ValueError(
                    "modality residual heads support only abag, "
                    "protein_peptide, and tcr_pmhc"
                )
            regression_by_modality = torch.stack(
                [
                    self.modality_task_residual_heads[
                        f"{modality}_regression"
                    ](regression_representation).squeeze(-1)
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                dim=1,
            )
            classification_by_modality = torch.stack(
                [
                    self.modality_task_residual_heads[
                        f"{modality}_classification"
                    ](classification_representation).squeeze(-1)
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                dim=1,
            )
            if self.modality_classification_residual_limit is not None:
                # Bound how far a small domain-specific head may move the
                # frozen base logit.  tanh has unit slope at zero, preserving
                # the exact zero-initialized behavior while preventing a
                # source-specific classifier from overwriting the base model.
                residual_limit = self.modality_classification_residual_limit
                classification_by_modality = residual_limit * torch.tanh(
                    classification_by_modality / residual_limit
                )
            selected_regression = regression_by_modality.gather(
                1, modality_index[:, None]
            ).squeeze(1)
            selected_classification = classification_by_modality.gather(
                1, modality_index[:, None]
            ).squeeze(1)
            regression_trainable = torch.tensor(
                [
                    f"{modality}_regression"
                    in self.trainable_modality_task_residual_heads
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                device=modality_index.device,
                dtype=torch.bool,
            )[modality_index]
            classification_trainable = torch.tensor(
                [
                    f"{modality}_classification"
                    in self.trainable_modality_task_residual_heads
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ],
                device=modality_index.device,
                dtype=torch.bool,
            )[modality_index]
            modality_residual_trainable_mask = torch.where(
                batch["is_regression"].bool(),
                regression_trainable,
                classification_trainable,
            )
            modality_residual_trainable_mask = (
                modality_residual_trainable_mask
                | shared_adapter_trainable_mask
                | task_adapter_trainable_mask
            )
            regression = regression + selected_regression
            classification_logit = (
                classification_logit + selected_classification
            )
            active_residual = torch.where(
                batch["is_regression"].bool(),
                selected_regression,
                selected_classification,
            )
            modality_residual_rms = (
                active_residual[modality_residual_trainable_mask]
                .float()
                .square()
                .mean()
                .sqrt()
                if bool(modality_residual_trainable_mask.any())
                else representation.new_zeros(())
            )
        regression_for_loss = regression
        classification_adaptation_delta = (
            classification_logit - base_classification_logit_for_adaptation
        )
        regression_for_absolute_loss = regression
        regression_for_relative_loss = regression
        modality_calibration_scale_mean = regression.new_ones(())
        modality_calibration_bias_rms = regression.new_zeros(())
        if self.use_modality_regression_calibration:
            raw_log_scale_by_modality = torch.stack(
                [
                    self.modality_regression_calibration_log_scale[modality]
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ]
            )
            bias_by_modality = torch.stack(
                [
                    self.modality_regression_calibration_bias[modality]
                    for modality in ("abag", "protein_peptide", "tcr_pmhc")
                ]
            )
            raw_log_scale = raw_log_scale_by_modality[modality_index]
            scale = torch.exp(
                self.modality_regression_calibration_log_scale_limit
                * torch.tanh(raw_log_scale)
            )
            bias = bias_by_modality[modality_index]
            regression_rank = regression
            # Public/evaluation predictions use the calibrated value. A
            # positive modality-wide affine map leaves Pearson/Spearman order
            # unchanged while making RMSE interpretable.
            regression = scale * regression_rank + bias
            # Absolute calibration cannot backpropagate into the rank head.
            regression_for_absolute_loss = (
                scale * regression_rank.detach() + bias
            )
            regression_for_relative_loss = regression_rank
            regression_for_loss = regression_for_absolute_loss
            modality_calibration_scale_mean = scale.mean()
            modality_calibration_bias_rms = bias.float().square().mean().sqrt()
        classification_logit_for_loss = classification_logit
        source_nuisance_penalty = regression.new_zeros(())
        source_nuisance_scale_mean = regression.new_ones(())
        source_nuisance_bias_rms = regression.new_zeros(())
        if self.use_source_nuisance_calibration:
            if "source_nuisance_index" not in batch:
                raise ValueError(
                    "source nuisance calibration requires source_nuisance_index"
                )
            source_index = batch["source_nuisance_index"].long()
            known = source_index >= 0
            if bool(known.any()):
                safe_index = source_index.clamp_min(0)
                raw_log_scale = self.source_nuisance_log_scale(
                    safe_index
                ).squeeze(-1)
                raw_regression_bias = self.source_nuisance_regression_bias(
                    safe_index
                ).squeeze(-1)
                raw_classification_bias = (
                    self.source_nuisance_classification_bias(safe_index)
                    .squeeze(-1)
                )
                log_scale = self.source_nuisance_log_scale_limit * torch.tanh(
                    raw_log_scale
                )
                scale = torch.exp(log_scale)
                regression_bias = self.source_nuisance_bias_limit * torch.tanh(
                    raw_regression_bias
                )
                classification_bias = (
                    self.source_nuisance_bias_limit
                    * torch.tanh(raw_classification_bias)
                )
                regression_for_loss = torch.where(
                    known, scale * regression + regression_bias, regression
                )
                # Preserve the historical source-calibration objective for old
                # configs. New modality calibration is mutually exclusive.
                regression_for_absolute_loss = regression_for_loss
                regression_for_relative_loss = regression_for_loss
                classification_logit_for_loss = torch.where(
                    known,
                    classification_logit + classification_bias,
                    classification_logit,
                )
                source_nuisance_penalty = (
                    raw_log_scale[known].square().mean()
                    + raw_regression_bias[known].square().mean()
                    + raw_classification_bias[known].square().mean()
                )
                source_nuisance_scale_mean = scale[known].mean()
                source_nuisance_bias_rms = torch.cat(
                    (regression_bias[known], classification_bias[known])
                ).square().mean().sqrt()
        return {
            "regression": regression,
            "classification_logit": classification_logit,
            "regression_for_loss": regression_for_loss,
            "regression_for_absolute_loss": regression_for_absolute_loss,
            "regression_for_relative_loss": regression_for_relative_loss,
            "classification_logit_for_loss": classification_logit_for_loss,
            "source_nuisance_penalty": source_nuisance_penalty,
            "source_nuisance_scale_mean": source_nuisance_scale_mean,
            "source_nuisance_bias_rms": source_nuisance_bias_rms,
            "representation": representation,
            "modality_residual_rms": modality_residual_rms,
            "modality_shared_adapter_rms": modality_shared_adapter_rms,
            "modality_task_adapter_rms": modality_task_adapter_rms,
            "esmc_role_fusion_rms": esmc_role_fusion_rms,
            "esmc_role_fusion_mean_square": (
                esmc_role_fusion_mean_square
            ),
            "esmc_role_receptor_tokens_mean": (
                esmc_role_receptor_tokens_mean
            ),
            "esmc_role_partner_tokens_mean": esmc_role_partner_tokens_mean,
            "esmc_cross_route_gate_scale_mean": (
                esmc_cross_route_gate_scale_mean
            ),
            "modality_regression_residual": selected_regression,
            "modality_classification_residual": selected_classification,
            "classification_adaptation_delta": classification_adaptation_delta,
            "modality_residual_trainable_mask": (
                modality_residual_trainable_mask
            ),
            "modality_calibration_scale_mean": (
                modality_calibration_scale_mean
            ),
            "modality_calibration_bias_rms": modality_calibration_bias_rms,
            "pp_pool_keep_fraction": pp_pool_keep_fraction,
            "pp_update_keep_fraction": pp_update_keep_fraction,
            "distogram_gate_mean": distogram_gate_mean,
            "distogram_residual_rms": distogram_residual_rms,
            "distogram_route_gate_scale_mean": (
                distogram_route_gate_scale_mean
            ),
            "contact_map_fraction": contact_map_fraction,
            "entmax_pl_support_fraction": entmax_pl_support_fraction,
            "entmax_lp_support_fraction": entmax_lp_support_fraction,
            "entmax_ll_support_fraction": entmax_ll_support_fraction,
            "entmax_cross_support_fraction": entmax_cross_support_fraction,
            "pair_block_cells": pair_block_mask.sum(dim=(1, 2)),
        }


def build_affinity_model(config: dict[str, Any]) -> nn.Module:
    """Build the locked public OriScore Stage-1 architecture."""
    values = dict(config)
    architecture = values.pop("architecture", None)
    if architecture == "interface_cross_symmetric_v2":
        from .model_interface_gated import (
            InterfaceCrossSymmetricAffinityModel,
        )

        return InterfaceCrossSymmetricAffinityModel(**values)
    raise ValueError(
        "this public release only supports "
        "architecture='interface_cross_symmetric_v2'; "
        f"got {architecture!r}"
    )
