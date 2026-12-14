"""
Unit tests for hybrid BBox panel-crop dataset generation and aligned synthetic context builder.
"""

import os
import pytest
from PIL import Image

from scripts.build_hybrid_context_datasets import (
    build_synthetic_context_record,
    build_synthetic_with_context,
    build_train_panel_crops,
    infer_figure_type,
    parse_markdown_headers_and_numeric_x,
)
from src.data.dataset import SciImageTableDataset
from src.data.preprocessor import format_qwen_vl_conversation
from src.utils.io import write_jsonl


def test_infer_figure_type_taxonomy():
    assert infer_figure_type(["2θ (°)", "200 °C", "300 °C"], True) == "multi spectra chart"
    assert infer_figure_type(["Wavenumber (cm⁻¹)", "Intensity"], True) == "spectra chart"
    assert infer_figure_type(["ALD cycles", "Thickness (left axis)", "Roughness (right axis)"], True) == "multi-axis chart"
    assert infer_figure_type(["Species", "Pathway A (eV)", "Pathway B (eV)"], False) == "reaction energy profile diagram"
    assert infer_figure_type(["Precursor Molecule", "Bond Length (Å)", "Adsorption Energy (eV)"], False) == "molecular structure diagram"
    assert infer_figure_type(["Panel", "Technique", "Scale bar", "Result"], False) == "image panel"
    assert infer_figure_type(["Stage", "Process", "Typical time (s)"], False) == "conceptual diagram"
    assert infer_figure_type(["Substrate", "ALD cycles", "Film thickness (nm)"], False) == "multiple line chart"
    assert infer_figure_type(["Condition", "Before (Å/cycle)", "After (Å/cycle)"], False) == "bar chart"
    assert infer_figure_type(["Temperature (°C)", "GPC (Å/cycle)"], True) == "line chart"
    assert infer_figure_type(["Purge time (s)", "150 °C", "200 °C"], True) == "multiple line chart"


def test_synthetic_context_never_leaks_table_cell_values():
    rec = {
        "id": "sci_imageminer__atomic_layer_etching__experimental_usecase__701__fig_4",
        "image": "images/sample.jpg",
        "table": (
            "| Ion Energy (eV) | Etch Rate (nm/cycle) |\n"
            "|---|---|\n"
            "| 47.321 | 0.9182 |\n"
            "| 89.654 | 1.7741 |"
        ),
    }
    enriched = build_synthetic_context_record(rec)

    assert enriched["subdomain"] == "Atomic Layer Etching"
    assert enriched["figure_type"] == "line chart"
    assert "- Paper Title:" in enriched["context"]
    assert "- Domain: Atomic Layer Etching" in enriched["context"]
    assert "- Figure Type: line chart" in enriched["context"]
    assert "- Figure Caption: Fig. 4." in enriched["context"]
    # Ground-truth numeric cell values must NEVER appear in the generated context or caption
    for forbidden_val in ("47.321", "0.9182", "89.654", "1.7741"):
        assert forbidden_val not in enriched["context"]
        assert forbidden_val not in enriched["caption"]


def test_build_train_panel_crops_multi_panel_only_and_scoped_context(tmp_path):
    raw_dir = tmp_path / "raw"
    (raw_dir / "images").mkdir(parents=True)

    # Create 2 synthetic RGB figures: one single-panel (must be skipped) and one 2-panel (must be cropped)
    img_single = raw_dir / "images" / "fig_single.jpg"
    img_multi = raw_dir / "images" / "fig_multi.jpg"
    Image.new("RGB", (200, 100), color=(255, 0, 0)).save(img_single)
    im = Image.new("RGB", (200, 100), color=(0, 0, 0))
    for x in range(100):
        for y in range(100):
            im.putpixel((x, y), (0, 255, 0))
            im.putpixel((x + 100, y), (0, 0, 255))
    im.save(img_multi)

    train_meta = [
        {
            "id": "fig_single",
            "sample_id": "fig_single",
            "file_name": "images/fig_single.jpg",
            "source_title": "Single Panel Paper",
            "subdomain": "atomic_layer_deposition",
            "caption": "Single caption",
            "classification": [{"panel_id": "a", "label": "line chart"}],
            "bbox": [{"panel_id": "a", "x": 0, "y": 0, "width": 200, "height": 100}],
            "data_extraction": [{"panel_id": "a", "data": "| X | Y |\n|---|---|\n| 1 | 2 |"}],
        },
        {
            "id": "fig_multi",
            "sample_id": "fig_multi",
            "file_name": "images/fig_multi.jpg",
            "source_title": "Multi Panel Paper",
            "subdomain": "atomic_layer_etching",
            "caption": "Multi caption (a) and (b)",
            "classification": [
                {"panel_id": "a", "label": "line chart"},
                {"panel_id": "b", "label": "molecular structure diagram"},
            ],
            "bbox": [
                {"panel_id": "a", "x": 0, "y": 0, "width": 100, "height": 100},
                {"panel_id": "b", "x": 100, "y": 0, "width": 100, "height": 100},
            ],
            "data_extraction": [
                {"panel_id": "a", "data": "| X | Y |\n|---|---|\n| 1 | 10 |"},
                {"panel_id": "b", "data": "| Group | Notes |\n|---|---|\n| OH | Surface |"},
            ],
        },
    ]
    meta_path = tmp_path / "train_metadata.jsonl"
    write_jsonl(train_meta, str(meta_path))

    out_dir = tmp_path / "train_panel_crops"
    records = build_train_panel_crops(
        train_metadata_path=str(meta_path),
        image_root=str(raw_dir),
        out_dir=str(out_dir),
        forbidden_metadata_paths=[],
    )

    assert len(records) == 2
    assert {r["id"] for r in records} == {"fig_multi__panel_a", "fig_multi__panel_b"}

    by_id = {r["id"]: r for r in records}
    assert "- Figure Type: line chart" in by_id["fig_multi__panel_a"]["context"]
    assert "molecular structure diagram" not in by_id["fig_multi__panel_a"]["context"]
    assert "- Figure Type: molecular structure diagram" in by_id["fig_multi__panel_b"]["context"]
    assert "line chart" not in by_id["fig_multi__panel_b"]["context"]

    # Verify cropped image dimensions
    crop_a = Image.open(out_dir / by_id["fig_multi__panel_a"]["image"])
    assert crop_a.size == (100, 100)


def test_build_train_panel_crops_blocks_val_test_leakage(tmp_path):
    raw_dir = tmp_path / "raw"
    (raw_dir / "images").mkdir(parents=True)
    Image.new("RGB", (100, 100)).save(raw_dir / "images" / "dup.jpg")

    train_meta = tmp_path / "train.jsonl"
    test_meta = tmp_path / "test.jsonl"
    rec = {
        "id": "leaked_fig",
        "sample_id": "leaked_fig",
        "file_name": "images/dup.jpg",
        "bbox": [{"panel_id": "a", "x": 0, "y": 0, "width": 50, "height": 50}],
        "data_extraction": [
            {"panel_id": "a", "data": "| A | B |\n|---|---|\n| 1 | 2 |"},
            {"panel_id": "b", "data": "| C | D |\n|---|---|\n| 3 | 4 |"},
        ],
    }
    write_jsonl([rec], str(train_meta))
    write_jsonl([{"id": "leaked_fig", "sample_id": "leaked_fig"}], str(test_meta))

    with pytest.raises(ValueError, match="Leakage guard triggered"):
        build_train_panel_crops(
            train_metadata_path=str(train_meta),
            image_root=str(raw_dir),
            out_dir=str(tmp_path / "out"),
            forbidden_metadata_paths=[str(test_meta)],
        )


def test_dataset_integrates_whole_crops_and_synthetic_with_context(tmp_path):
    # 1. Real whole figure
    proc_dir = tmp_path / "processed"
    (proc_dir / "images").mkdir(parents=True)
    Image.new("RGB", (80, 80), color=(10, 20, 30)).save(proc_dir / "images" / "whole.jpg")
    whole_jsonl = proc_dir / "train_with_context.jsonl"
    write_jsonl([{
        "id": "real_whole_1",
        "image": "images/whole.jpg",
        "table": "| X | Y |\n|---|---|\n| 1 | 2 |",
        "context": "- Paper Title: Real Paper\n- Domain: Atomic Layer Deposition\n- Figure Type: line chart\n- Figure Caption: Fig. 1.",
    }], str(whole_jsonl))

    # 2. Panel crop
    crops_dir = proc_dir / "train_panel_crops"
    (crops_dir / "images").mkdir(parents=True)
    Image.new("RGB", (60, 60), color=(30, 40, 50)).save(crops_dir / "images" / "crop_a.jpg")
    crops_jsonl = crops_dir / "train_with_context.jsonl"
    write_jsonl([{
        "id": "real_whole_1__panel_a",
        "image": "images/crop_a.jpg",
        "table": "| X | Y |\n|---|---|\n| 1 | 2 |",
        "context": "- Paper Title: Real Paper\n- Domain: Atomic Layer Deposition\n- Figure Type: line chart\n- Figure Caption: Fig. 1.",
    }], str(crops_jsonl))

    # 3. Synthetic with context
    synth_dir = tmp_path / "synthetic_270"
    (synth_dir / "images").mkdir(parents=True)
    Image.new("RGB", (70, 70), color=(50, 60, 70)).save(synth_dir / "images" / "s1.jpg")
    synth_raw = synth_dir / "train.jsonl"
    synth_ctx = synth_dir / "train_with_context.jsonl"
    write_jsonl([{
        "id": "sci_imageminer__atomic_layer_deposition__experimental_usecase__700__fig_1",
        "image": "images/s1.jpg",
        "table": "| Temperature (°C) | GPC (Å/cycle) |\n|---|---|\n| 200 | 1.1 |",
    }], str(synth_raw))
    build_synthetic_with_context(str(synth_raw), str(synth_ctx))

    ds = SciImageTableDataset(
        data_path=str(whole_jsonl),
        full_extra_data_paths=[str(crops_jsonl), str(synth_ctx)],
        double_table_aug_prob=0.0,
        seed=42,
    )
    assert len(ds) == 3
    for i in range(len(ds)):
        sample = ds[i]
        assert sample["context"] and "- Domain:" in sample["context"]
        assert os.path.exists(sample["image_path"])
        msgs = format_qwen_vl_conversation(
            image=sample["image"],
            target_table=sample["table"],
            context=sample["context"],
        )
        assert "Context:\n" in msgs[1]["content"][1]["text"]
