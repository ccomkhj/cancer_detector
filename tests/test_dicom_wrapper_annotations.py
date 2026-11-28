"""Annotation pass-through in the one-shot DICOM wrapper (mri/service/pipeline.py).

The seam is dicom_mapper's ``_process_single_vendor_zip``: a fake records what the
wrapper forwards and then halts the run, so no model or real DICOM is needed.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import mri.service.pipeline as pipeline


pipeline._import_dicom_mapper()
# import_module, not `import a.b.c as x`: `dicom_mapper.cli` the attribute is a click
# group that shadows the `dicom_mapper.cli` package.
dm_pipeline = importlib.import_module("dicom_mapper.cli.pipeline")
from dicom_mapper.io.export import PNGExporter  # noqa: E402


class _Halt(Exception):
    """Raised by the fake after recording, to stop the wrapper before inference."""


@pytest.fixture
def calls(monkeypatch):
    recorded = []

    def fake(zip_path, case_name, output_root, group_name, resampler, exporter, **kwargs):
        recorded.append({"zip_path": Path(zip_path), **kwargs})
        error = fake.errors.get(Path(zip_path).name)
        raise error if error is not None else _Halt()

    fake.errors = {}
    monkeypatch.setattr(dm_pipeline, "_process_single_vendor_zip", fake)
    return recorded, fake


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "m_best.pt").write_bytes(b"")
    (d / "resolved_config.yaml").write_text("{}\n")
    return d


def _zip(tmp_path, name):
    zips = tmp_path / "zips"
    zips.mkdir(exist_ok=True)
    z = zips / name
    z.write_bytes(b"")
    return z


# --- single case -----------------------------------------------------------


def test_single_forwards_annotation_dir_and_segment_map(tmp_path, run_dir, calls):
    recorded, _ = calls
    z = _zip(tmp_path, "case A.zip")
    ann = tmp_path / "ann"
    ann.mkdir()
    seg_map = {"Segment_1": "prostate", "Segment_2": "target"}

    with pytest.raises(_Halt):
        pipeline.run_dicom_segmentation(
            z, run_dir, tmp_path / "out", annotation_dir=ann, segment_map=seg_map,
        )

    assert len(recorded) == 1
    assert Path(recorded[0]["annotation_dir"]) == ann
    assert recorded[0]["segment_map"] == seg_map


def test_single_default_forwards_no_annotation(tmp_path, run_dir, calls):
    recorded, _ = calls
    z = _zip(tmp_path, "case A.zip")

    with pytest.raises(_Halt):
        pipeline.run_dicom_segmentation(z, run_dir, tmp_path / "out")

    assert recorded[0]["annotation_dir"] is None
    assert recorded[0]["segment_map"] is None


def test_single_segment_map_without_annotation_dir_is_rejected(tmp_path, run_dir, calls):
    recorded, _ = calls
    z = _zip(tmp_path, "case A.zip")

    with pytest.raises(ValueError, match="segment_map requires annotation_dir"):
        pipeline.run_dicom_segmentation(
            z, run_dir, tmp_path / "out", segment_map={"Segment_1": "prostate"},
        )
    assert recorded == []


def test_single_annotation_contract_error_raises(tmp_path, run_dir, calls):
    _, fake = calls
    z = _zip(tmp_path, "case A.zip")
    ann = tmp_path / "ann"
    ann.mkdir()
    fake.errors["case A.zip"] = ValueError("seg.nrrd: segment 'Foo' maps to no channel")

    with pytest.raises(ValueError, match="maps to no channel"):
        pipeline.run_dicom_segmentation(z, run_dir, tmp_path / "out", annotation_dir=ann)


# --- batch -----------------------------------------------------------------


def test_batch_forwards_one_subdir_per_zip_stem(tmp_path, run_dir, calls):
    recorded, _ = calls
    za = _zip(tmp_path, "SIEMENS A 3T.zip")
    zb = _zip(tmp_path, "Philips B 1,5T.zip")
    root = tmp_path / "ann"
    (root / "SIEMENS A 3T").mkdir(parents=True)
    (root / "Philips B 1,5T").mkdir()
    seg_map = {"Segment_1": "prostate"}

    r = pipeline.run_dicom_segmentation_batch(
        [za, zb], run_dir, tmp_path / "out", annotations_dir=root, segment_map=seg_map,
    )

    forwarded = {c["zip_path"].name: Path(c["annotation_dir"]) for c in recorded}
    assert forwarded == {za.name: root / "SIEMENS A 3T", zb.name: root / "Philips B 1,5T"}
    assert all(c["segment_map"] == seg_map for c in recorded)
    assert r["num_failed"] == 2  # both halted by the fake after recording


def test_batch_default_forwards_no_annotation(tmp_path, run_dir, calls):
    recorded, _ = calls
    za = _zip(tmp_path, "a.zip")

    pipeline.run_dicom_segmentation_batch([za], run_dir, tmp_path / "out")

    assert recorded[0]["annotation_dir"] is None
    assert recorded[0]["segment_map"] is None


def test_batch_missing_subdir_is_hard_error_before_any_case(tmp_path, run_dir, calls):
    recorded, _ = calls
    za = _zip(tmp_path, "a.zip")
    zb = _zip(tmp_path, "b.zip")
    root = tmp_path / "ann"
    (root / "a").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="b.zip"):
        pipeline.run_dicom_segmentation_batch(
            [za, zb], run_dir, tmp_path / "out", annotations_dir=root,
            continue_on_error=True,
        )
    assert recorded == []


def test_batch_segment_map_without_annotations_dir_is_rejected(tmp_path, run_dir, calls):
    recorded, _ = calls
    za = _zip(tmp_path, "a.zip")

    with pytest.raises(ValueError, match="segment_map requires annotations_dir"):
        pipeline.run_dicom_segmentation_batch(
            [za], run_dir, tmp_path / "out", segment_map={"Segment_1": "prostate"},
        )
    assert recorded == []


def test_batch_annotation_contract_error_is_failed_row_and_batch_continues(
    tmp_path, run_dir, calls,
):
    recorded, fake = calls
    za = _zip(tmp_path, "a.zip")
    zb = _zip(tmp_path, "b.zip")
    root = tmp_path / "ann"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    fake.errors["a.zip"] = ValueError("a.seg.nrrd: segment 'Foo' maps to no channel")

    r = pipeline.run_dicom_segmentation_batch(
        [za, zb], run_dir, tmp_path / "out", annotations_dir=root,
    )

    assert [c["zip_path"].name for c in recorded] == ["a.zip", "b.zip"]
    row_a = next(e for e in r["errors"] if e["zip"] == str(za))
    assert row_a["error"].startswith("ValueError:")
    assert "maps to no channel" in row_a["error"]


# --- report ----------------------------------------------------------------


def test_report_draws_gt_contours_from_staged_vendor_masks(tmp_path):
    """Masks staged the way dicom_mapper writes them light up the existing GT overlay."""
    staging = tmp_path / "_aligned"
    case_id = "case_auto/case_x"
    case_dir = staging / case_id
    z, h, w = 3, 32, 32
    for i in range(z):
        (case_dir / "t2").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((h, w), 100, np.uint8)).save(case_dir / "t2" / f"{i:04d}.png")
    prostate = np.zeros((z, h, w), np.uint8)
    prostate[1, 8:24, 8:24] = 1
    lesion = np.zeros((z, h, w), np.uint8)
    lesion[1, 12:16, 12:16] = 1
    exporter = PNGExporter()
    exporter.export_mask_volume_to_png(prostate, case_dir / "mask_prostate")
    exporter.export_mask_volume_to_png(lesion, case_dir / "mask_target1")

    preds = tmp_path / "predictions" / case_id
    preds.mkdir(parents=True)
    np.save(preds / "prostate_prob.npy", np.zeros((z, h, w), np.float32))
    np.save(preds / "target_prob.npy", np.zeros((z, h, w), np.float32))

    report = tmp_path / "report.html"
    pipeline.generate_html_report(
        case_output_dir=preds, case_id=case_id, metadata_root=staging, report_path=report,
    )

    html = report.read_text()
    assert "id='gt-toggle'" in html
    assert html.count("class='gt-layer'") == 1  # only slice 1 carries GT
