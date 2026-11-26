"""Interface-first affinity heads with optional gated entity context.

This module is deliberately separate from :mod:`esm_affinity.model`.  The
historical ``pairupdate_v1`` class and all of its state-dict names remain
available for exact reproduction.  ``interface_gated_v1`` reuses that tested
pair trunk, but gives it a stricter semantic contract:

* PairUpdateBlocks update only A->B and B->A cells.
* The shared readout pools only those cross-interface cells.
* Each entity is summarized independently from ESMC singles when available,
  or from its off-diagonal intra-entity pair cells otherwise.
* A small shared gate decides how much of each role-specific context residual
  to add to the cross-interface representation.

In notation, the implementation follows

``h_cross = Pool(Z_AB, Z_BA)``
``c_A, c_B = EntityContext(A), EntityContext(B)``
``h = h_cross + g_A P_A(c_A) + g_B P_B(c_B)``.

``interface_cross_only_v1`` is the strict phase-1 donor.  It keeps the same
parameter names as ``interface_gated_v1`` for checkpoint compatibility, but
freezes and bypasses both entity-context branches so its prediction is exactly
``h_cross``.  The historical architectures remain untouched.

``interface_cross_symmetric_v2`` is a separate Stage-1 donor rather than an
in-place modification of v1.  It ties row/column type embeddings, summarizes
A->B and B->A independently, and fuses them with exchange-invariant mean,
absolute-difference, and product features.  It contains no active entity
context, so later stages can test context additions without contaminating the
shared interaction donor.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .model import (
    AffinityPairModel,
    _masked_max,
    _masked_mean,
    _masked_node_max,
    _masked_node_mean,
    _without_diagonal,
)


def _pop_disabled(values: dict[str, Any], name: str) -> None:
    """Remove a legacy switch while rejecting an active competing pathway."""
    value = values.pop(name, False)
    if bool(value):
        raise ValueError(
            f"interface_gated_v1 does not combine with {name}=true; "
            "entity context is provided by its dedicated gated pathway"
        )


def _pop_empty(values: dict[str, Any], name: str) -> None:
    value = values.pop(name, None)
    if value:
        raise ValueError(
            f"interface_gated_v1 does not combine with non-empty {name}"
        )


class _EntityContextEncoder(nn.Module):
    """Shared entity encoder for polymer singles or intra-entity pairs."""

    def __init__(
        self,
        *,
        single_dim: int,
        pair_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.single_projection = nn.Sequential(
            nn.LayerNorm(single_dim),
            nn.Linear(single_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.single_summary = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, pair_dim),
            nn.SiLU(),
        )
        # Non-ESMC entities (currently small molecules and, in future, other
        # polymers) retain a compact off-diagonal self-context.  Bias-free
        # projections keep an empty/single-token context exactly zero.
        self.pair_summary = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pair_dim, bias=False),
        )

    def forward(
        self,
        single: torch.Tensor,
        single_mask: torch.Tensor,
        projected_pair: torch.Tensor,
        intra_entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projected_single = self.single_projection(single)
        single_context = self.single_summary(
            torch.cat(
                (
                    _masked_node_mean(projected_single, single_mask),
                    _masked_node_max(projected_single, single_mask),
                ),
                dim=-1,
            )
        )
        pair_context = self.pair_summary(
            _masked_mean(projected_pair, intra_entity_mask)
        )
        uses_single = single_mask.any(dim=1)
        context = torch.where(
            uses_single.unsqueeze(-1), single_context, pair_context
        )
        return context, uses_single


class _SymmetricEntityGate(nn.Module):
    """One shared gate evaluated with swapped focal/partner contexts."""

    def __init__(
        self,
        *,
        pair_dim: int,
        hidden_dim: int,
        dropout: float,
        gate_init: float,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(3 * pair_dim),
            nn.Linear(3 * pair_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(self.network[-1].bias, float(gate_init))

    def forward(
        self,
        cross: torch.Tensor,
        focal: torch.Tensor,
        partner: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(
            self.network(torch.cat((cross, focal, partner), dim=-1))
        )


class _SymmetricEntityContextEncoder(nn.Module):
    """Pool single-token and intra-entity pair features identically.

    ESMC singles are projected to ``pair_dim``. Saved pair cells have already
    passed through the donor's ``saved_pair_projection`` and therefore need no
    second full N x N linear transform. Both sources then use the same masked
    mean/max statistics and the same summary MLP. This gives protein and
    ligand/polymer fallback contexts the same semantic width and pooling
    contract without pretending that their raw features are interchangeable.
    """

    def __init__(
        self,
        *,
        single_dim: int,
        pair_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.single_stem = nn.Sequential(
            nn.LayerNorm(single_dim),
            nn.Linear(single_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        if hidden_dim != pair_dim:
            raise ValueError(
                "symmetric context requires entity_context_hidden_dim == "
                "pair_dim because saved pair cells are already projected"
            )
        self.shared_summary = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, pair_dim),
            nn.SiLU(),
        )

    def _summarize_nodes(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.shared_summary(
            torch.cat(
                (
                    _masked_node_mean(values, mask),
                    _masked_node_max(values, mask),
                ),
                dim=-1,
            )
        )

    def _summarize_pairs(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.shared_summary(
            torch.cat(
                (
                    _masked_mean(values, mask),
                    _masked_max(values, mask),
                ),
                dim=-1,
            )
        )

    def forward(
        self,
        single: torch.Tensor,
        single_mask: torch.Tensor,
        projected_pair: torch.Tensor,
        intra_entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        single_features = self.single_stem(single)
        single_context = self._summarize_nodes(
            single_features, single_mask
        )
        pair_context = self._summarize_pairs(
            projected_pair, intra_entity_mask
        )
        uses_single = single_mask.any(dim=1)
        has_pair_context = intra_entity_mask.flatten(1).any(dim=1)
        context = torch.where(
            uses_single.unsqueeze(-1), single_context, pair_context
        )
        has_context = uses_single | has_pair_context
        context = torch.where(
            has_context.unsqueeze(-1), context, torch.zeros_like(context)
        )
        return context, uses_single


class InterfaceGatedAffinityModel(AffinityPairModel):
    """Shared cross-interface trunk plus gated A/B entity contexts."""

    architecture = "interface_gated_v1"

    def __init__(
        self,
        input_pair_dim: int = 256,
        single_dim: int = 2560,
        pair_dim: int = 256,
        num_pair_blocks: int = 2,
        expansion_ratio: int = 4,
        dropout: float = 0.1,
        entity_context_hidden_dim: int = 128,
        entity_gate_hidden_dim: int = 128,
        entity_context_dropout: float | None = None,
        entity_context_gate_init: float = -2.0,
        entity_context_residual_limit: float = 0.5,
        entity_context_exclude_diagonal: bool = True,
        entity_context_require_a_single: bool = False,
        entity_context_enabled: bool = True,
        entity_context_train_only: bool = False,
        entity_context_readout_train_only: bool = False,
        **legacy_values: Any,
    ) -> None:
        if entity_context_hidden_dim <= 0:
            raise ValueError("entity_context_hidden_dim must be positive")
        if entity_gate_hidden_dim <= 0:
            raise ValueError("entity_gate_hidden_dim must be positive")
        if entity_context_residual_limit <= 0.0:
            raise ValueError("entity_context_residual_limit must be positive")
        context_dropout = (
            float(dropout)
            if entity_context_dropout is None
            else float(entity_context_dropout)
        )
        if not 0.0 <= context_dropout < 1.0:
            raise ValueError("entity_context_dropout must be in [0, 1)")

        # Competing historical late-fusion/adaptation branches are excluded
        # from the first unified architecture.  Keeping the base small makes
        # the PL/PP scratch-versus-transfer experiment causally interpretable.
        for name in (
            "include_pp_pool",
            "include_ll_max_pool",
            "include_partner_single_features",
            "include_esmc_role_fusion",
            "include_esmc_cross_fusion",
            "use_modality_task_fusion_gates",
            "use_modality_task_residual_heads",
            "use_modality_shared_representation_adapters",
            "use_modality_task_representation_adapters",
            "use_modality_task_readout_experts",
            "freeze_base_for_modality_residual_heads",
            "use_modality_regression_calibration",
            "use_source_nuisance_calibration",
        ):
            _pop_disabled(legacy_values, name)
        for name in (
            "pp_pair_block_context_tasks",
            "trainable_modality_task_residual_heads",
            "trainable_modality_shared_adapters",
            "trainable_modality_task_adapters",
            "trainable_modality_task_readout_experts",
            "trainable_base_prefixes",
        ):
            _pop_empty(legacy_values, name)
        if float(legacy_values.pop("pp_pool_group_dropout", 0.0)) != 0.0:
            raise ValueError("interface_gated_v1 requires pp_pool_group_dropout=0")
        if float(legacy_values.pop("pp_update_group_dropout", 0.0)) != 0.0:
            raise ValueError("interface_gated_v1 requires pp_update_group_dropout=0")
        requested_pooling = legacy_values.pop("pair_pooling_strategy", None)
        if requested_pooling not in (None, "interface_cross_only"):
            raise ValueError(
                "interface_gated_v1 fixes pair_pooling_strategy to "
                "'interface_cross_only'"
            )
        # These legacy switches are superseded by the stricter symmetric
        # interface mask and the dedicated context-diagonal setting.
        legacy_values.pop("exclude_pp_from_pair_blocks", None)
        legacy_values.pop("exclude_pp_diagonal_from_pooling", None)
        legacy_values.pop("exclude_ll_diagonal_from_pooling", None)

        super().__init__(
            input_pair_dim=input_pair_dim,
            single_dim=single_dim,
            pair_dim=pair_dim,
            num_pair_blocks=num_pair_blocks,
            expansion_ratio=expansion_ratio,
            dropout=dropout,
            include_pp_pool=False,
            include_ll_max_pool=False,
            exclude_pp_from_pair_blocks=False,
            pair_pooling_strategy="legacy_mean_max",
            include_partner_single_features=False,
            include_esmc_role_fusion=False,
            include_esmc_cross_fusion=False,
            use_modality_task_fusion_gates=False,
            use_modality_task_residual_heads=False,
            use_modality_shared_representation_adapters=False,
            use_modality_task_representation_adapters=False,
            use_modality_task_readout_experts=False,
            freeze_base_for_modality_residual_heads=False,
            use_modality_regression_calibration=False,
            use_source_nuisance_calibration=False,
            **legacy_values,
        )
        self.interface_only_pair_blocks = True
        self.pair_pooling_strategy = "interface_cross_only"
        self.entity_context_exclude_diagonal = bool(
            entity_context_exclude_diagonal
        )
        self.entity_context_require_a_single = bool(
            entity_context_require_a_single
        )
        self.entity_context_enabled = bool(entity_context_enabled)
        self.entity_context_train_only = bool(entity_context_train_only)
        self.entity_context_readout_train_only = bool(
            entity_context_readout_train_only
        )
        if (
            self.entity_context_train_only
            and self.entity_context_readout_train_only
        ):
            raise ValueError(
                "entity_context_train_only and "
                "entity_context_readout_train_only are mutually exclusive"
            )
        if (
            self.entity_context_train_only
            or self.entity_context_readout_train_only
        ) and not self.entity_context_enabled:
            raise ValueError(
                "entity-context staged training requires "
                "entity_context_enabled=true"
            )
        self.entity_context_residual_limit = float(
            entity_context_residual_limit
        )

        # The inherited v1 readout expects cross-mean/cross-max/LL-mean.
        # Replace it only in this subclass with the two-branch interface pool.
        self.readout = nn.Sequential(
            nn.LayerNorm(2 * pair_dim),
            nn.Linear(2 * pair_dim, pair_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.entity_context_encoder = _EntityContextEncoder(
            single_dim=single_dim,
            pair_dim=pair_dim,
            hidden_dim=entity_context_hidden_dim,
            dropout=context_dropout,
        )
        self.entity_a_projection = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, pair_dim),
            nn.SiLU(),
            nn.Dropout(context_dropout),
            nn.Linear(pair_dim, pair_dim, bias=False),
        )
        self.entity_b_projection = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, pair_dim),
            nn.SiLU(),
            nn.Dropout(context_dropout),
            nn.Linear(pair_dim, pair_dim, bias=False),
        )
        # Start as an exact cross-interface model.  This gives the new context
        # branches a clean causal interpretation and permits future migration
        # from a cross-only donor without changing its step-zero predictions.
        nn.init.zeros_(self.entity_a_projection[-1].weight)
        nn.init.zeros_(self.entity_b_projection[-1].weight)
        self.entity_gate = _SymmetricEntityGate(
            pair_dim=pair_dim,
            hidden_dim=entity_gate_hidden_dim,
            dropout=context_dropout,
            gate_init=entity_context_gate_init,
        )
        if not self.entity_context_enabled:
            # Keep the dormant modules in the checkpoint so a phase-2
            # interface_gated_v1 model can load this donor strictly and then
            # train TT/RR context.  Frozen parameters are intentionally absent
            # from DDP reduction, avoiding unused-parameter traversal.
            for module in (
                self.entity_context_encoder,
                self.entity_a_projection,
                self.entity_b_projection,
                self.entity_gate,
            ):
                module.requires_grad_(False)
        elif self.entity_context_train_only:
            # Stage 2a: preserve the learned cross-interface donor exactly and
            # optimize only the newly activated TT/RR context pathway.  The
            # context modules are defined before this switch so their state
            # names remain identical to the phase-1 cross-only checkpoint.
            self.requires_grad_(False)
            for module in self._entity_context_modules():
                module.requires_grad_(True)
        elif self.entity_context_readout_train_only:
            # Stage 2b: retain the Stage-1 interaction trunk while allowing
            # the newly learned entity contexts and the downstream predictor
            # to co-adapt. Pair projections/PairUpdateBlocks remain frozen;
            # setting entity_context_train_only=false alone would incorrectly
            # unfreeze the complete model.
            self.requires_grad_(False)
            for module in self._entity_context_readout_modules():
                module.requires_grad_(True)

    def _entity_context_modules(self) -> tuple[nn.Module, ...]:
        return (
            self.entity_context_encoder,
            self.entity_a_projection,
            self.entity_b_projection,
            self.entity_gate,
        )

    def _entity_context_readout_modules(self) -> tuple[nn.Module, ...]:
        return (
            *self._entity_context_modules(),
            self.readout,
            self.regression_head,
            self.classification_head,
        )

    def train(self, mode: bool = True) -> "InterfaceGatedAffinityModel":
        super().train(mode)
        if self.entity_context_train_only:
            # Frozen dropout/normalization layers must behave deterministically
            # during Stage 2a.  Only the context path remains in train mode.
            for child in self.children():
                child.eval()
            for module in self._entity_context_modules():
                module.train(mode)
        elif self.entity_context_readout_train_only:
            # Stage 2b uses train-mode dropout only in the context/final
            # readout pathway. The frozen cross-interface donor stays
            # deterministic and cannot drift through normalization state.
            for child in self.children():
                child.eval()
            for module in self._entity_context_readout_modules():
                module.train(mode)
        return self

    def _bounded_context(self, values: torch.Tensor) -> torch.Tensor:
        limit = self.entity_context_residual_limit
        return limit * torch.tanh(values / limit)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        outputs = super().forward(batch)
        cross_representation = outputs["representation"]

        if not self.entity_context_enabled:
            zero = cross_representation.new_zeros(())
            outputs.update(
                {
                    "entity_a_context_gate_mean": zero,
                    "entity_b_context_gate_mean": zero,
                    "entity_a_context_residual_rms": zero,
                    "entity_b_context_residual_rms": zero,
                    "entity_a_single_context_fraction": zero,
                    "entity_b_single_context_fraction": zero,
                }
            )
            return outputs

        protein_mask = batch["protein_mask"].bool()
        node_mask = batch["node_mask"].bool()
        partner_mask = node_mask & ~protein_mask
        single_mask = batch.get("single_mask")
        if single_mask is None:
            # Historical PL batches always provide receptor ESMC rows.  This
            # fallback preserves that contract for compact synthetic callers.
            single_mask = protein_mask
        else:
            single_mask = single_mask.bool()
        if bool((protein_mask.sum(dim=1) == 0).any()):
            raise ValueError("interface_gated_v1 received an empty entity A")
        if bool((partner_mask.sum(dim=1) == 0).any()):
            raise ValueError("interface_gated_v1 received an empty entity B")
        if (
            self.entity_context_require_a_single
            and bool((protein_mask & ~single_mask).any())
        ):
            raise ValueError(
                "entity A is missing ESMC single features; regenerate the "
                "single-feature manifest before using interface_gated_v1"
            )

        projected_pair = self.saved_pair_projection(batch["saved_pair"])
        entity_a_pair_mask = protein_mask.unsqueeze(2) & protein_mask.unsqueeze(1)
        entity_b_pair_mask = partner_mask.unsqueeze(2) & partner_mask.unsqueeze(1)
        if self.entity_context_exclude_diagonal:
            entity_a_pair_mask = _without_diagonal(entity_a_pair_mask)
            entity_b_pair_mask = _without_diagonal(entity_b_pair_mask)

        context_a, a_uses_single = self.entity_context_encoder(
            batch["protein_single"],
            single_mask & protein_mask,
            projected_pair,
            entity_a_pair_mask,
        )
        context_b, b_uses_single = self.entity_context_encoder(
            batch["protein_single"],
            single_mask & partner_mask,
            projected_pair,
            entity_b_pair_mask,
        )
        residual_a = self._bounded_context(
            self.entity_a_projection(context_a)
        )
        residual_b = self._bounded_context(
            self.entity_b_projection(context_b)
        )
        gate_a = self.entity_gate(
            cross_representation, context_a, context_b
        )
        gate_b = self.entity_gate(
            cross_representation, context_b, context_a
        )
        representation = (
            cross_representation + gate_a * residual_a + gate_b * residual_b
        )

        regression = self.regression_head(representation).squeeze(-1)
        classification_logit = self.classification_head(
            representation
        ).squeeze(-1)
        outputs.update(
            {
                "regression": regression,
                "classification_logit": classification_logit,
                "regression_for_loss": regression,
                "regression_for_absolute_loss": regression,
                "regression_for_relative_loss": regression,
                "classification_logit_for_loss": classification_logit,
                "classification_adaptation_delta": (
                    classification_logit.new_zeros(classification_logit.shape)
                ),
                "representation": representation,
                "entity_a_context_gate_mean": gate_a.mean(),
                "entity_b_context_gate_mean": gate_b.mean(),
                "entity_a_context_residual_rms": (
                    residual_a.float().square().mean().sqrt()
                ),
                "entity_b_context_residual_rms": (
                    residual_b.float().square().mean().sqrt()
                ),
                "entity_a_single_context_fraction": (
                    a_uses_single.float().mean()
                ),
                "entity_b_single_context_fraction": (
                    b_uses_single.float().mean()
                ),
            }
        )
        return outputs


class InterfaceGatedSymmetricContextModel(InterfaceGatedAffinityModel):
    """Interface donor plus source-aligned symmetric entity contexts.

    This is a separate architecture rather than an in-place change to v1, so
    every historical ``interface_gated_v1`` checkpoint retains its exact
    module graph and state-dict contract.  The cross-interface trunk/readout
    are inherited unchanged.  Only the context path is replaced:

    * ESMC tokens are projected to the width already produced by the donor's
      saved-pair projection;
    * both sources are summarized by masked mean + masked max;
    * the summary MLP and residual projector are shared across entity roles;
    * the existing swapped-input symmetric gate controls each residual.
    """

    architecture = "interface_gated_v2_symmetric_context"

    def __init__(
        self,
        *args: Any,
        entity_context_hidden_dim: int = 256,
        entity_context_dropout: float | None = None,
        entity_context_enabled: bool = True,
        entity_context_train_only: bool = False,
        entity_context_readout_train_only: bool = False,
        **values: Any,
    ) -> None:
        if entity_context_hidden_dim <= 0:
            raise ValueError("entity_context_hidden_dim must be positive")
        if entity_context_train_only and entity_context_readout_train_only:
            raise ValueError(
                "entity_context_train_only and "
                "entity_context_readout_train_only are mutually exclusive"
            )
        if (
            entity_context_train_only or entity_context_readout_train_only
        ) and not entity_context_enabled:
            raise ValueError(
                "entity-context staged training requires "
                "entity_context_enabled=true"
            )

        # Build the byte-compatible v1 cross donor first, without allowing its
        # staged-freezing branch to run before the v2 modules exist.
        super().__init__(
            *args,
            entity_context_hidden_dim=entity_context_hidden_dim,
            entity_context_dropout=entity_context_dropout,
            entity_context_enabled=entity_context_enabled,
            entity_context_train_only=False,
            entity_context_readout_train_only=False,
            **values,
        )
        pair_dim = int(self.regression_head.in_features)
        single_dim = int(
            self.entity_context_encoder.single_projection[0].normalized_shape[
                0
            ]
        )
        context_dropout = (
            float(values.get("dropout", 0.1))
            if entity_context_dropout is None
            else float(entity_context_dropout)
        )

        # Remove the v1-only asymmetric modules.  Distinct v2 names make an
        # accidental strict load of a v1 context impossible and auditable.
        del self.entity_context_encoder
        del self.entity_a_projection
        del self.entity_b_projection
        self.symmetric_entity_context_encoder = _SymmetricEntityContextEncoder(
            single_dim=single_dim,
            pair_dim=pair_dim,
            hidden_dim=entity_context_hidden_dim,
            dropout=context_dropout,
        )
        self.entity_projection = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, pair_dim),
            nn.SiLU(),
            nn.Dropout(context_dropout),
            nn.Linear(pair_dim, pair_dim, bias=False),
        )
        # A newly introduced v2 context must reproduce the loaded cross-only
        # donor exactly before optimization.
        nn.init.zeros_(self.entity_projection[-1].weight)

        self.entity_context_train_only = bool(entity_context_train_only)
        self.entity_context_readout_train_only = bool(
            entity_context_readout_train_only
        )
        if not self.entity_context_enabled:
            for module in self._entity_context_modules():
                module.requires_grad_(False)
        elif self.entity_context_train_only:
            self.requires_grad_(False)
            for module in self._entity_context_modules():
                module.requires_grad_(True)
        elif self.entity_context_readout_train_only:
            self.requires_grad_(False)
            for module in self._entity_context_readout_modules():
                module.requires_grad_(True)

    def _entity_context_modules(self) -> tuple[nn.Module, ...]:
        return (
            self.symmetric_entity_context_encoder,
            self.entity_projection,
            self.entity_gate,
        )

    def _entity_context_readout_modules(self) -> tuple[nn.Module, ...]:
        return (
            *self._entity_context_modules(),
            self.readout,
            self.regression_head,
            self.classification_head,
        )

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        # Call the affinity base directly: the v1 parent forward references
        # its deliberately removed asymmetric context modules.
        outputs = AffinityPairModel.forward(self, batch)
        cross_representation = outputs["representation"]

        if not self.entity_context_enabled:
            zero = cross_representation.new_zeros(())
            outputs.update(
                {
                    "entity_a_context_gate_mean": zero,
                    "entity_b_context_gate_mean": zero,
                    "entity_a_context_residual_rms": zero,
                    "entity_b_context_residual_rms": zero,
                    "entity_a_single_context_fraction": zero,
                    "entity_b_single_context_fraction": zero,
                }
            )
            return outputs

        protein_mask = batch["protein_mask"].bool()
        node_mask = batch["node_mask"].bool()
        partner_mask = node_mask & ~protein_mask
        single_mask = batch.get("single_mask")
        if single_mask is None:
            single_mask = protein_mask
        else:
            single_mask = single_mask.bool()
        if bool((protein_mask.sum(dim=1) == 0).any()):
            raise ValueError(
                "interface_gated_v2_symmetric_context received an empty "
                "entity A"
            )
        if bool((partner_mask.sum(dim=1) == 0).any()):
            raise ValueError(
                "interface_gated_v2_symmetric_context received an empty "
                "entity B"
            )
        if (
            self.entity_context_require_a_single
            and bool((protein_mask & ~single_mask).any())
        ):
            raise ValueError(
                "entity A is missing ESMC single features; regenerate the "
                "single-feature manifest before using "
                "interface_gated_v2_symmetric_context"
            )

        projected_pair = self.saved_pair_projection(batch["saved_pair"])
        entity_a_pair_mask = (
            protein_mask.unsqueeze(2) & protein_mask.unsqueeze(1)
        )
        entity_b_pair_mask = (
            partner_mask.unsqueeze(2) & partner_mask.unsqueeze(1)
        )
        if self.entity_context_exclude_diagonal:
            entity_a_pair_mask = _without_diagonal(entity_a_pair_mask)
            entity_b_pair_mask = _without_diagonal(entity_b_pair_mask)

        context_a, a_uses_single = self.symmetric_entity_context_encoder(
            batch["protein_single"],
            single_mask & protein_mask,
            projected_pair,
            entity_a_pair_mask,
        )
        context_b, b_uses_single = self.symmetric_entity_context_encoder(
            batch["protein_single"],
            single_mask & partner_mask,
            projected_pair,
            entity_b_pair_mask,
        )
        residual_a = self._bounded_context(
            self.entity_projection(context_a)
        )
        residual_b = self._bounded_context(
            self.entity_projection(context_b)
        )
        gate_a = self.entity_gate(
            cross_representation, context_a, context_b
        )
        gate_b = self.entity_gate(
            cross_representation, context_b, context_a
        )
        representation = (
            cross_representation + gate_a * residual_a + gate_b * residual_b
        )

        regression = self.regression_head(representation).squeeze(-1)
        classification_logit = self.classification_head(
            representation
        ).squeeze(-1)
        outputs.update(
            {
                "regression": regression,
                "classification_logit": classification_logit,
                "regression_for_loss": regression,
                "regression_for_absolute_loss": regression,
                "regression_for_relative_loss": regression,
                "classification_logit_for_loss": classification_logit,
                "classification_adaptation_delta": (
                    classification_logit.new_zeros(
                        classification_logit.shape
                    )
                ),
                "representation": representation,
                "entity_a_context_gate_mean": gate_a.mean(),
                "entity_b_context_gate_mean": gate_b.mean(),
                "entity_a_context_residual_rms": (
                    residual_a.float().square().mean().sqrt()
                ),
                "entity_b_context_residual_rms": (
                    residual_b.float().square().mean().sqrt()
                ),
                "entity_a_single_context_fraction": (
                    a_uses_single.float().mean()
                ),
                "entity_b_single_context_fraction": (
                    b_uses_single.float().mean()
                ),
            }
        )
        return outputs


class _PostPairBlockLoRA(nn.Module):
    """Zero-start low-rank residual adapter for a pair representation.

    This is an activation-space LoRA adapter rather than an in-place rewrite
    of the ESMFold2 ``PairUpdateBlock`` implementation.  Keeping it outside
    the donor block makes the adaptation explicit, checkpoint-auditable, and
    removable while still allowing gradients to reshape the representation
    passed from one frozen PairUpdateBlock to the next.
    """

    def __init__(
        self,
        pair_dim: int,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("pair_lora_rank must be positive")
        if alpha <= 0.0:
            raise ValueError("pair_lora_alpha must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("pair_lora_dropout must be in [0, 1)")
        self.scale = float(alpha) / float(rank)
        self.norm = nn.LayerNorm(pair_dim)
        self.down = nn.Linear(pair_dim, rank, bias=False)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(rank, pair_dim, bias=False)
        # The new architecture reproduces the selected symmetric Stage-2a
        # donor exactly before its first optimizer update.
        nn.init.zeros_(self.up.weight)

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return self.scale * self.up(
            self.dropout(self.activation(self.down(self.norm(pair))))
        )


class InterfaceGatedSymmetricContextPairLoRAModel(
    InterfaceGatedSymmetricContextModel
):
    """Symmetric PP Stage-2a model with post-PairUpdate low-rank adapters.

    The selected Stage-2a donor, its loss, and its three-modality sampling
    protocol remain unchanged.  The trainable scope is expanded only through
    one zero-initialized low-rank residual after every PairUpdateBlock.  The
    original symmetric-context architecture remains untouched for exact
    reproduction of previous experiments.
    """

    architecture = "interface_gated_v2_symmetric_context_pair_lora"

    def __init__(
        self,
        *args: Any,
        pair_lora_rank: int = 16,
        pair_lora_alpha: float = 16.0,
        pair_lora_dropout: float = 0.1,
        context_pair_lora_train_only: bool = False,
        context_pair_lora_readout_train_only: bool = False,
        **values: Any,
    ) -> None:
        if values.get("entity_context_train_only", False) or values.get(
            "entity_context_readout_train_only", False
        ):
            raise ValueError(
                "use context_pair_lora_train_only for the pair-LoRA staged "
                "architecture; legacy entity-context train-only switches "
                "must be false"
            )
        values.pop("entity_context_train_only", None)
        values.pop("entity_context_readout_train_only", None)
        if (
            context_pair_lora_train_only
            and context_pair_lora_readout_train_only
        ):
            raise ValueError(
                "context_pair_lora_train_only and "
                "context_pair_lora_readout_train_only are mutually exclusive"
            )
        super().__init__(
            *args,
            entity_context_train_only=False,
            entity_context_readout_train_only=False,
            **values,
        )
        pair_dim = int(self.regression_head.in_features)
        self.pair_lora_adapters = nn.ModuleList(
            [
                _PostPairBlockLoRA(
                    pair_dim=pair_dim,
                    rank=int(pair_lora_rank),
                    alpha=float(pair_lora_alpha),
                    dropout=float(pair_lora_dropout),
                )
                for _ in self.pair_blocks
            ]
        )
        self.context_pair_lora_train_only = bool(
            context_pair_lora_train_only
        )
        self.context_pair_lora_readout_train_only = bool(
            context_pair_lora_readout_train_only
        )
        self._pair_lora_forward_rms: list[torch.Tensor] = []
        if self.context_pair_lora_train_only:
            self.requires_grad_(False)
            for module in self._entity_context_modules():
                module.requires_grad_(True)
            self.pair_lora_adapters.requires_grad_(True)
        elif self.context_pair_lora_readout_train_only:
            # Expanded joint Stage 2: retain the learned TR/RT donor and its
            # PairUpdateBlocks exactly, while allowing TT/RR context, final
            # readout/heads and explicit low-rank pair deltas to co-adapt.
            # This is intentionally narrower than a full-model fine-tune.
            self.requires_grad_(False)
            for module in self._entity_context_readout_modules():
                module.requires_grad_(True)
            self.pair_lora_adapters.requires_grad_(True)

    def train(
        self, mode: bool = True
    ) -> "InterfaceGatedSymmetricContextPairLoRAModel":
        super().train(mode)
        if (
            self.context_pair_lora_train_only
            or self.context_pair_lora_readout_train_only
        ):
            # A frozen donor must not acquire stochastic drift through its
            # dropout layers. Only explicitly selected Stage-2 branches stay
            # in train mode.
            for child in self.children():
                child.eval()
            context_modules = (
                self._entity_context_readout_modules()
                if self.context_pair_lora_readout_train_only
                else self._entity_context_modules()
            )
            for module in context_modules:
                module.train(mode)
            self.pair_lora_adapters.train(mode)
        return self

    def _after_pair_block(
        self,
        pair: torch.Tensor,
        pair_block_mask: torch.Tensor,
        block_index: int,
    ) -> torch.Tensor:
        residual = self.pair_lora_adapters[block_index](pair)
        residual = residual * pair_block_mask.unsqueeze(-1).to(residual.dtype)
        self._pair_lora_forward_rms.append(
            residual.float().square().mean().sqrt()
        )
        return pair + residual

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        self._pair_lora_forward_rms = []
        outputs = super().forward(batch)
        if self._pair_lora_forward_rms:
            outputs["pair_lora_residual_rms"] = torch.stack(
                self._pair_lora_forward_rms
            ).mean()
        else:
            outputs["pair_lora_residual_rms"] = outputs[
                "representation"
            ].new_zeros(())
        return outputs


class InterfaceGatedSymmetricContextModalityPairLoRAModel(
    InterfaceGatedSymmetricContextPairLoRAModel
):
    """Frozen shared Pair-LoRA donor with PP-modality-specific deltas.

    The selected symmetric-context Pair-LoRA donor remains frozen.  Each PP
    modality receives one zero-start activation-space LoRA after every frozen
    PairUpdateBlock.  Regression and classification additionally receive
    independent zero-start scalar residual heads.  Exact metadata routing
    means that a case activates only its own modality adapter and task head;
    no learned gate can leak source prevalence across modalities.

    This class intentionally keeps the donor's ``pair_lora_adapters`` state
    names unchanged.  A historical shared-Pair-LoRA checkpoint can therefore
    initialize it exactly while the new ``modality_pair_lora_adapters`` and
    ``modality_task_residual_heads`` are admitted as missing zero-start paths.
    """

    architecture = (
        "interface_gated_v2_symmetric_context_modality_pair_lora"
    )
    _MODALITIES = ("abag", "protein_peptide", "tcr_pmhc")
    _TASKS = ("regression", "classification")

    def __init__(
        self,
        *args: Any,
        modality_pair_lora_rank: int = 16,
        modality_pair_lora_alpha: float = 16.0,
        modality_pair_lora_dropout: float = 0.1,
        modality_task_residual_hidden_dim: int = 32,
        modality_classification_residual_limit: float | None = 1.0,
        **values: Any,
    ) -> None:
        if values.get("context_pair_lora_train_only", False):
            raise ValueError(
                "the routed Pair-LoRA model freezes the shared donor; set "
                "context_pair_lora_train_only=false"
            )
        values.pop("context_pair_lora_train_only", None)
        if modality_task_residual_hidden_dim <= 0:
            raise ValueError(
                "modality_task_residual_hidden_dim must be positive"
            )
        if (
            modality_classification_residual_limit is not None
            and modality_classification_residual_limit <= 0.0
        ):
            raise ValueError(
                "modality_classification_residual_limit must be positive "
                "or null"
            )
        super().__init__(
            *args,
            context_pair_lora_train_only=False,
            **values,
        )
        pair_dim = int(self.regression_head.in_features)
        self.modality_pair_lora_adapters = nn.ModuleDict(
            {
                modality: nn.ModuleList(
                    [
                        _PostPairBlockLoRA(
                            pair_dim=pair_dim,
                            rank=int(modality_pair_lora_rank),
                            alpha=float(modality_pair_lora_alpha),
                            dropout=float(modality_pair_lora_dropout),
                        )
                        for _ in self.pair_blocks
                    ]
                )
                for modality in self._MODALITIES
            }
        )
        route_names = {
            f"{modality}_{task}"
            for modality in self._MODALITIES
            for task in self._TASKS
        }
        self.modality_task_residual_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(pair_dim),
                    nn.Linear(pair_dim, modality_task_residual_hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(float(values.get("dropout", 0.1))),
                    nn.Linear(modality_task_residual_hidden_dim, 1),
                )
                for name in sorted(route_names)
            }
        )
        for head in self.modality_task_residual_heads.values():
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.modality_classification_residual_limit = (
            None
            if modality_classification_residual_limit is None
            else float(modality_classification_residual_limit)
        )
        self.trainable_modality_task_residual_heads = frozenset(route_names)
        self._active_modality_index: torch.Tensor | None = None
        self._shared_pair_lora_forward_rms: list[torch.Tensor] = []
        self._modality_pair_lora_forward_rms: list[torch.Tensor] = []

        # Freeze the complete selected donor, including its learned shared
        # Pair-LoRA. Only the routed deltas and independent output residuals
        # are optimized in this controlled continuation.
        self.requires_grad_(False)
        self.modality_pair_lora_adapters.requires_grad_(True)
        self.modality_task_residual_heads.requires_grad_(True)

    def train(
        self, mode: bool = True
    ) -> "InterfaceGatedSymmetricContextModalityPairLoRAModel":
        super().train(mode)
        # Frozen donor dropout must not drift. Enable stochasticity only in
        # the newly trainable routed paths.
        for child in self.children():
            child.eval()
        if mode:
            self.modality_pair_lora_adapters.train(True)
            self.modality_task_residual_heads.train(True)
        return self

    def _after_pair_block(
        self,
        pair: torch.Tensor,
        pair_block_mask: torch.Tensor,
        block_index: int,
    ) -> torch.Tensor:
        modality_index = self._active_modality_index
        if modality_index is None:
            raise RuntimeError(
                "modality routing state is missing before PairUpdateBlock"
            )
        mask = pair_block_mask.unsqueeze(-1).to(pair.dtype)
        shared_residual = self.pair_lora_adapters[block_index](pair) * mask
        modality_residual = torch.zeros_like(pair)
        for modality_value, modality in enumerate(self._MODALITIES):
            case_index = torch.nonzero(
                modality_index == modality_value, as_tuple=False
            ).flatten()
            if case_index.numel() == 0:
                # DDP uses find_unused_parameters=False. Preserve an explicit
                # zero-gradient edge for a route that is absent on this rank
                # without evaluating its adapter on the full N x N tensor.
                adapter = self.modality_pair_lora_adapters[modality][
                    block_index
                ]
                zero_edge = sum(
                    parameter.sum() * 0.0
                    for parameter in adapter.parameters()
                )
                modality_residual = modality_residual + zero_edge
                continue
            selected = self.modality_pair_lora_adapters[modality][
                block_index
            ](pair.index_select(0, case_index))
            selected_mask = mask.index_select(0, case_index)
            modality_residual = modality_residual.index_copy(
                0, case_index, selected * selected_mask
            )
        self._shared_pair_lora_forward_rms.append(
            shared_residual.float().square().mean().sqrt()
        )
        self._modality_pair_lora_forward_rms.append(
            modality_residual.float().square().mean().sqrt()
        )
        # Preserve the historical diagnostic as the complete active LoRA
        # correction, while exposing shared/routed components separately.
        self._pair_lora_forward_rms.append(
            (shared_residual + modality_residual)
            .float()
            .square()
            .mean()
            .sqrt()
        )
        return pair + shared_residual + modality_residual

    def _route_heads(
        self,
        representation: torch.Tensor,
        modality_index: torch.Tensor,
        task: str,
    ) -> torch.Tensor:
        values = torch.stack(
            [
                self.modality_task_residual_heads[
                    f"{modality}_{task}"
                ](representation)
                for modality in self._MODALITIES
            ],
            dim=1,
        )
        gather_index = modality_index[:, None, None].expand(-1, 1, 1)
        return values.gather(1, gather_index).squeeze(1).squeeze(-1)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        if "modality_index" not in batch or "is_regression" not in batch:
            raise ValueError(
                f"{self.architecture} requires modality_index and "
                "is_regression"
            )
        modality_index = batch["modality_index"].long()
        is_regression = batch["is_regression"].bool()
        if modality_index.ndim != 1 or modality_index.shape != is_regression.shape:
            raise ValueError(
                "modality_index and is_regression must have one value per case"
            )
        if bool(((modality_index < 0) | (modality_index >= 3)).any()):
            raise ValueError("modality_index values must be in [0, 2]")

        self._active_modality_index = modality_index
        self._shared_pair_lora_forward_rms = []
        self._modality_pair_lora_forward_rms = []
        try:
            outputs = super().forward(batch)
        finally:
            self._active_modality_index = None

        representation = outputs["representation"]
        regression_residual = self._route_heads(
            representation, modality_index, "regression"
        )
        classification_residual = self._route_heads(
            representation, modality_index, "classification"
        )
        if self.modality_classification_residual_limit is not None:
            limit = self.modality_classification_residual_limit
            classification_residual = limit * torch.tanh(
                classification_residual / limit
            )
        regression = outputs["regression"] + regression_residual
        classification_logit = (
            outputs["classification_logit"] + classification_residual
        )
        active_residual = torch.where(
            is_regression, regression_residual, classification_residual
        )
        zero = representation.new_zeros(())
        outputs.update(
            {
                "regression": regression,
                "classification_logit": classification_logit,
                "regression_for_loss": regression,
                "regression_for_absolute_loss": regression,
                "regression_for_relative_loss": regression,
                "classification_logit_for_loss": classification_logit,
                "classification_adaptation_delta": classification_residual,
                "modality_regression_residual": regression_residual,
                "modality_classification_residual": classification_residual,
                "modality_residual_trainable_mask": torch.ones_like(
                    is_regression
                ),
                "modality_residual_rms": (
                    active_residual.float().square().mean().sqrt()
                ),
                "shared_pair_lora_residual_rms": (
                    torch.stack(self._shared_pair_lora_forward_rms).mean()
                    if self._shared_pair_lora_forward_rms
                    else zero
                ),
                "modality_pair_lora_residual_rms": (
                    torch.stack(self._modality_pair_lora_forward_rms).mean()
                    if self._modality_pair_lora_forward_rms
                    else zero
                ),
            }
        )
        return outputs


class InterfaceGatedTaskAdapterModel(InterfaceGatedAffinityModel):
    """Frozen unified donor with independent modality/task adapters.

    This Stage-2b architecture deliberately leaves ``interface_gated_v1``
    untouched.  It loads a Stage-2a checkpoint into the byte-compatible
    shared donor, freezes the cross-interface trunk *and* the learned entity
    context, and adds only six small, metadata-routed adaptation paths.  A
    route consists of a bounded representation residual and a scalar residual
    head.  Regression and classification therefore never share trainable
    Stage-2b parameters, while the zero-initialized paths reproduce the donor
    prediction exactly at step zero.
    """

    architecture = "interface_gated_v1_task_adapters"
    _MODALITIES = ("abag", "protein_peptide", "tcr_pmhc")
    _TASKS = ("regression", "classification")

    def __init__(
        self,
        *args: Any,
        modality_task_adapter_hidden_dim: int = 64,
        modality_task_adapter_limit: float = 0.25,
        modality_task_residual_hidden_dim: int = 32,
        modality_classification_residual_limit: float | None = 1.0,
        trainable_modality_task_routes: list[str] | None = None,
        **values: Any,
    ) -> None:
        if modality_task_adapter_hidden_dim <= 0:
            raise ValueError("modality_task_adapter_hidden_dim must be positive")
        if modality_task_adapter_limit <= 0.0:
            raise ValueError("modality_task_adapter_limit must be positive")
        if modality_task_residual_hidden_dim <= 0:
            raise ValueError("modality_task_residual_hidden_dim must be positive")
        if (
            modality_classification_residual_limit is not None
            and modality_classification_residual_limit <= 0.0
        ):
            raise ValueError(
                "modality_classification_residual_limit must be positive or null"
            )
        if values.get("entity_context_train_only", False) or values.get(
            "entity_context_readout_train_only", False
        ):
            raise ValueError(
                "interface_gated_v1_task_adapters freezes the Stage-2a donor; "
                "both entity-context staged-training switches must be false"
            )

        super().__init__(*args, **values)
        pair_dim = int(self.regression_head.in_features)
        dropout = float(values.get("dropout", 0.1))
        route_names = {
            f"{modality}_{task}"
            for modality in self._MODALITIES
            for task in self._TASKS
        }
        selected = (
            route_names
            if trainable_modality_task_routes is None
            else {str(name) for name in trainable_modality_task_routes}
        )
        unknown = selected - route_names
        if unknown:
            raise ValueError(
                "unknown trainable_modality_task_routes: "
                f"{sorted(unknown)}"
            )
        if not selected:
            raise ValueError("trainable_modality_task_routes cannot be empty")

        self.modality_task_adapter_limit = float(
            modality_task_adapter_limit
        )
        self.modality_classification_residual_limit = (
            None
            if modality_classification_residual_limit is None
            else float(modality_classification_residual_limit)
        )
        self.trainable_modality_task_routes = frozenset(selected)
        self.modality_task_representation_adapters = nn.ModuleDict(
            {
                name: nn.Sequential(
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
                for name in sorted(route_names)
            }
        )
        self.modality_task_residual_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(pair_dim),
                    nn.Linear(pair_dim, modality_task_residual_hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(modality_task_residual_hidden_dim, 1),
                )
                for name in sorted(route_names)
            }
        )
        for adapter in self.modality_task_representation_adapters.values():
            nn.init.zeros_(adapter[-1].weight)
        for head in self.modality_task_residual_heads.values():
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

        # Freeze every Stage-2a parameter, including the shared TR donor,
        # entity context, shared readout, and shared task heads.  Only the
        # explicitly selected route modules are allowed to update.
        self.requires_grad_(False)
        for name in self.trainable_modality_task_routes:
            self.modality_task_representation_adapters[name].requires_grad_(
                True
            )
            self.modality_task_residual_heads[name].requires_grad_(True)

    def train(self, mode: bool = True) -> "InterfaceGatedTaskAdapterModel":
        super().train(mode)
        # ``requires_grad=False`` alone does not disable dropout.  Keep the
        # donor and inactive routes deterministic and enable train mode only
        # for the selected lightweight experts.
        for child in self.children():
            child.eval()
        if mode:
            for name in self.trainable_modality_task_routes:
                self.modality_task_representation_adapters[name].train(True)
                self.modality_task_residual_heads[name].train(True)
        return self

    def _route_values(
        self,
        modules: nn.ModuleDict,
        representation: torch.Tensor,
        modality_index: torch.Tensor,
        task: str,
    ) -> torch.Tensor:
        values = torch.stack(
            [
                modules[f"{modality}_{task}"](representation)
                for modality in self._MODALITIES
            ],
            dim=1,
        )
        gather_shape = (-1, 1, *values.shape[2:])
        gather_index = modality_index.view(-1, 1, *([1] * (values.ndim - 2)))
        gather_index = gather_index.expand(*gather_shape)
        return values.gather(1, gather_index).squeeze(1)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        outputs = super().forward(batch)
        if "modality_index" not in batch or "is_regression" not in batch:
            raise ValueError(
                "interface_gated_v1_task_adapters requires modality_index "
                "and is_regression"
            )
        modality_index = batch["modality_index"].long()
        is_regression = batch["is_regression"].bool()
        if modality_index.ndim != 1 or modality_index.shape != is_regression.shape:
            raise ValueError(
                "modality_index and is_regression must have one value per case"
            )
        if bool(((modality_index < 0) | (modality_index >= 3)).any()):
            raise ValueError("modality_index values must be in [0, 2]")

        representation = outputs["representation"]
        regression_adapter = self._route_values(
            self.modality_task_representation_adapters,
            representation,
            modality_index,
            "regression",
        )
        classification_adapter = self._route_values(
            self.modality_task_representation_adapters,
            representation,
            modality_index,
            "classification",
        )
        limit = self.modality_task_adapter_limit
        regression_adapter = limit * torch.tanh(regression_adapter / limit)
        classification_adapter = limit * torch.tanh(
            classification_adapter / limit
        )
        regression_representation = representation + regression_adapter
        classification_representation = (
            representation + classification_adapter
        )

        base_regression = self.regression_head(
            regression_representation
        ).squeeze(-1)
        base_classification = self.classification_head(
            classification_representation
        ).squeeze(-1)
        regression_residual = self._route_values(
            self.modality_task_residual_heads,
            regression_representation,
            modality_index,
            "regression",
        ).squeeze(-1)
        classification_residual = self._route_values(
            self.modality_task_residual_heads,
            classification_representation,
            modality_index,
            "classification",
        ).squeeze(-1)
        if self.modality_classification_residual_limit is not None:
            residual_limit = self.modality_classification_residual_limit
            classification_residual = residual_limit * torch.tanh(
                classification_residual / residual_limit
            )

        donor_regression = outputs["regression"].detach()
        donor_classification = outputs["classification_logit"].detach()
        regression = base_regression + regression_residual
        classification_logit = base_classification + classification_residual
        regression_adaptation_delta = regression - donor_regression
        classification_adaptation_delta = (
            classification_logit - donor_classification
        )
        route_names = tuple(sorted(self.trainable_modality_task_routes))
        route_is_trainable = torch.zeros_like(is_regression)
        for modality_value, modality in enumerate(self._MODALITIES):
            for task in self._TASKS:
                route = f"{modality}_{task}"
                if route not in route_names:
                    continue
                task_mask = is_regression if task == "regression" else ~is_regression
                route_is_trainable |= (
                    (modality_index == modality_value) & task_mask
                )
        active_adapter = torch.where(
            is_regression.unsqueeze(-1),
            regression_adapter,
            classification_adapter,
        )
        active_residual = torch.where(
            is_regression,
            regression_adaptation_delta,
            classification_adaptation_delta,
        )
        zero = representation.new_zeros(())
        outputs.update(
            {
                "regression": regression,
                "classification_logit": classification_logit,
                "regression_for_loss": regression,
                "regression_for_absolute_loss": regression,
                "regression_for_relative_loss": regression,
                "classification_logit_for_loss": classification_logit,
                "classification_adaptation_delta": (
                    classification_adaptation_delta
                ),
                "modality_regression_residual": regression_adaptation_delta,
                "modality_classification_residual": (
                    classification_adaptation_delta
                ),
                "modality_residual_trainable_mask": route_is_trainable,
                "modality_task_adapter_rms": (
                    active_adapter[route_is_trainable]
                    .float()
                    .square()
                    .mean()
                    .sqrt()
                    if bool(route_is_trainable.any())
                    else zero
                ),
                "modality_residual_rms": (
                    active_residual[route_is_trainable]
                    .float()
                    .square()
                    .mean()
                    .sqrt()
                    if bool(route_is_trainable.any())
                    else zero
                ),
            }
        )
        return outputs


class InterfaceCrossOnlyAffinityModel(InterfaceGatedAffinityModel):
    """Strict TR/RT-only phase-1 model with phase-2-compatible state names."""

    architecture = "interface_cross_only_v1"

    def __init__(self, *args: Any, **values: Any) -> None:
        requested = values.pop("entity_context_enabled", False)
        if bool(requested):
            raise ValueError(
                "interface_cross_only_v1 requires "
                "entity_context_enabled=false"
            )
        super().__init__(*args, entity_context_enabled=False, **values)


class InterfaceCrossSymmetricAffinityModel(InterfaceCrossOnlyAffinityModel):
    """Exchange-invariant bidirectional interface donor for Stage 1.

    The model deliberately preserves the two directed pair views until the
    readout.  Each direction contributes masked mean and masked max summaries;
    the readout sees only commutative combinations of those summaries.  A
    shared node-type embedding is used for row and column roles, avoiding an
    otherwise hidden source of directional asymmetry.
    """

    architecture = "interface_cross_symmetric_v2"

    def __init__(self, *args: Any, **values: Any) -> None:
        super().__init__(*args, **values)
        pair_dim = int(self.regression_head.in_features)
        dropout = float(values.get("dropout", 0.1))

        # Base AffinityPairModel uses distinct row/column type embeddings.
        # Stage 1 instead shares a single embedding so transposing the directed
        # interface cannot introduce a learned role-specific offset.
        shared_type = nn.Embedding(2, pair_dim)
        with torch.no_grad():
            shared_type.weight.copy_(
                0.5 * (self.row_type.weight + self.col_type.weight)
            )
        self.row_type = shared_type
        self.col_type = shared_type

        self.pair_pooling_strategy = "interface_cross_symmetric"
        # Two statistics per direction and three commutative fusion branches:
        # mean(u,v), |u-v|, and u*v -> 6 * pair_dim total.
        self.readout = nn.Sequential(
            nn.LayerNorm(6 * pair_dim),
            nn.Linear(6 * pair_dim, pair_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
