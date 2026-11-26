from __future__ import annotations

import csv
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_locked_release_contract() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/stage1_interface_cross_symmetric_v2_step7500.yaml").read_text()
    )
    assert config["release"]["architecture"] == "interface_cross_symmetric_v2"
    assert config["release"]["checkpoint_step"] == 7500
    assert config["release"]["checkpoint_included"] is False
    assert config["model"]["entity_context_enabled"] is False
    assert config["feature_contract"]["receptor_self_required"] is False
    assert config["feature_contract"]["partner_self_required"] is False


def test_examples_have_public_schema() -> None:
    for modality in ("pl", "pp", "pn", "nl"):
        with (ROOT / f"examples/{modality}.csv").open(newline="") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == ["uid", "receptor", "partner"]
            row = next(reader)
            assert all(row[column] for column in reader.fieldnames)


def test_checkpoint_not_committed() -> None:
    assert not list((ROOT / "checkpoints").glob("*.pt"))
