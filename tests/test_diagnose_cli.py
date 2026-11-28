"""Smoke tests for `python -m mri.cli.diagnose` argparse + run-dir resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from mri.cli.diagnose import resolve_run_dir, RunDirError


def test_resolve_run_dir_release_layout(tmp_path: Path) -> None:
    (tmp_path / "model_best.pt").write_bytes(b"")
    (tmp_path / "resolved_config.yaml").write_text("task:\n  name: segmentation\n")

    paths = resolve_run_dir(tmp_path)

    assert paths.checkpoint == tmp_path / "model_best.pt"
    assert paths.resolved_config == tmp_path / "resolved_config.yaml"


def test_resolve_run_dir_training_layout(tmp_path: Path) -> None:
    (tmp_path / "myrun_best.pt").write_bytes(b"")
    (tmp_path / "myrun_resolved_config.yaml").write_text("task:\n  name: segmentation\n")

    paths = resolve_run_dir(tmp_path)

    assert paths.checkpoint == tmp_path / "myrun_best.pt"
    assert paths.resolved_config == tmp_path / "myrun_resolved_config.yaml"


def test_resolve_run_dir_missing_checkpoint(tmp_path: Path) -> None:
    (tmp_path / "resolved_config.yaml").write_text("")
    with pytest.raises(RunDirError, match="No .*_best\\.pt"):
        resolve_run_dir(tmp_path)


def test_resolve_run_dir_missing_config(tmp_path: Path) -> None:
    (tmp_path / "model_best.pt").write_bytes(b"")
    with pytest.raises(RunDirError, match="resolved_config.yaml"):
        resolve_run_dir(tmp_path)


def test_resolve_run_dir_multiple_checkpoints(tmp_path: Path) -> None:
    (tmp_path / "a_best.pt").write_bytes(b"")
    (tmp_path / "b_best.pt").write_bytes(b"")
    (tmp_path / "resolved_config.yaml").write_text("")
    with pytest.raises(RunDirError, match="Multiple .*_best\\.pt"):
        resolve_run_dir(tmp_path)


def test_resolve_run_dir_multiple_configs(tmp_path: Path) -> None:
    (tmp_path / "model_best.pt").write_bytes(b"")
    (tmp_path / "a_resolved_config.yaml").write_text("")
    (tmp_path / "b_resolved_config.yaml").write_text("")
    with pytest.raises(RunDirError, match="Multiple .*_resolved_config\\.yaml"):
        resolve_run_dir(tmp_path)


import sys
from unittest.mock import patch

import numpy as np
import torch

from mri.cli import diagnose


def _stub_dataloader_factory():
    def loader():
        for case_idx in range(2):
            for slice_idx in range(3):
                images = torch.zeros(1, 5, 8, 8)
                masks = torch.zeros(1, 2, 8, 8)
                masks[0, 0, 2:6, 2:6] = 1
                if slice_idx == 1 and case_idx == 0:
                    masks[0, 1, 3:5, 3:5] = 1
                meta = {
                    "case_id": [f"case_{case_idx:02d}"],
                    "slice_idx": [slice_idx],
                    "class": [case_idx + 1],
                }
                yield (images, masks, meta)
    return list(loader())


class _StubModel(torch.nn.Module):
    def forward(self, x):
        b, _, h, w = x.shape
        out = torch.full((b, 2, h, w), -10.0)
        out[:, 0] = 10.0
        return out


def _seed_run_dir(tmp_path: Path, metadata_path: Path) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "model_best.pt").write_bytes(b"")
    (run_dir / "resolved_config.yaml").write_text(
        "task:\n  name: segmentation\n"
        "metrics:\n  segmentation_threshold: 0.5\n"
        f"data:\n  metadata: {metadata_path}\n  split_file: dummy\n  num_workers: 0\n  stack_depth: 5\n"
        "model:\n  name: simple_unet\n  params: {}\n"
        "inference:\n  batch_size: 1\n  device: cpu\n"
    )
    return run_dir


def _seed_metadata(data_root: Path, cases: dict) -> Path:
    """Write an aligned_v2 ``metadata.json`` with the given ``cases`` block."""
    import json
    data_root.mkdir(parents=True, exist_ok=True)
    path = data_root / "metadata.json"
    path.write_text(json.dumps({"cases": cases, "samples": []}))
    return path


def _run_main(run_dir: Path) -> int:
    def fake_build(cfg, split):
        return _stub_dataloader_factory(), {"case_00": 3, "case_01": 3}

    with patch.object(diagnose, "_build_model_and_dataloader", fake_build), \
         patch.object(diagnose, "_load_checkpoint", lambda model, path, device: None), \
         patch.object(diagnose, "_create_segmentation_model", lambda name, **params: _StubModel()):
        return diagnose.main([str(run_dir), "--split", "val"])


def test_diagnose_main_end_to_end(tmp_path: Path) -> None:
    metadata_path = _seed_metadata(
        tmp_path / "data", {"case_00": {"num_slices": 3}, "case_01": {"num_slices": 3}},
    )
    run_dir = _seed_run_dir(tmp_path, metadata_path)

    rc = _run_main(run_dir)

    assert rc == 0
    diag = run_dir / "diagnostic"
    assert (diag / "predictions" / "case_00" / "prob.npz").exists()
    assert (diag / "predictions" / "case_01" / "prob.npz").exists()
    assert (diag / "metrics_by_case.csv").exists()
    assert (diag / "metrics_by_class.csv").exists()
    assert (diag / "label_audit.csv").exists()
    assert (diag / "report.html").exists()

    import csv
    with (diag / "metrics_by_case.csv").open() as f:
        case_rows = list(csv.DictReader(f))
    assert len(case_rows) == 2
    case_ids = {r["case_id"] for r in case_rows}
    assert case_ids == {"case_00", "case_01"}

    with (diag / "label_audit.csv").open() as f:
        audit_rows = list(csv.DictReader(f))
    # case_01 has class_label=2 but empty GT lesion → class_mask_inconsistent fires.
    assert any("class_mask_inconsistent" in r["flags"] for r in audit_rows), audit_rows

    html = (diag / "report.html").read_text(encoding="utf-8")
    assert "Diagnostic" in html
    assert "case_01" in html  # surfaced via audit queue (class_mask_inconsistent)
    # No failures with the stub model.
    assert "case(s) skipped" not in html


def test_diagnose_main_persists_spacing_rescaled_to_prediction_grid(tmp_path: Path) -> None:
    """Metadata spacing describes the native T2 grid (read from the first T2 PNG);
    the dump expresses it on the 8x8 prediction grid. A case without spacing omits it."""
    import json
    from PIL import Image

    data_root = tmp_path / "data"
    metadata_path = _seed_metadata(data_root, {
        "case_00": {"num_slices": 3, "voxel_spacing_mm": [3.0, 0.5, 0.25]},
        "case_01": {"num_slices": 3},
    })
    t2_dir = data_root / "case_00" / "t2"
    t2_dir.mkdir(parents=True)
    for i in range(3):
        Image.new("L", (32, 16)).save(t2_dir / f"{i:04d}.png")  # W=32, H=16
    run_dir = _seed_run_dir(tmp_path, metadata_path)

    assert _run_main(run_dir) == 0

    predictions = run_dir / "diagnostic" / "predictions"
    meta_00 = json.loads((predictions / "case_00" / "meta.json").read_text())
    assert meta_00["voxel_spacing_mm"] == [3.0, 1.0, 1.0]
    meta_01 = json.loads((predictions / "case_01" / "meta.json").read_text())
    assert "voxel_spacing_mm" not in meta_01
