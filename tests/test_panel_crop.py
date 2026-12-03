"""
Unit tests for per-panel cropping, prediction, context building, and official prediction merging.
"""

from PIL import Image

from src.inference.panels import (
    build_panel_context,
    crop_panel,
    merge_panel_predictions,
    predict_panels,
)

T1 = "| x | y |\n|---|---|\n| 1 | 10 |"
T2 = "| e | i |\n|---|---|\n| 1.5 | 400 |"
T3 = "| t | v |\n|---|---|\n| 0 | 5 |"


def _image():
    return Image.new("RGB", (200, 100))


def test_crop_uses_the_bbox():
    crop = crop_panel(_image(), {"x": 10, "y": 20, "width": 50, "height": 30})
    assert crop.size == (50, 30)


def test_crop_is_clamped_to_the_image():
    crop = crop_panel(_image(), {"x": 150, "y": 80, "width": 100, "height": 100})
    assert crop.size == (50, 20)


def test_predict_panels_keeps_first_table_per_panel():
    seen = []

    def fake_predict(crop):
        seen.append(crop.size)
        return f"{T1}\n\n{T2}" if crop.size == (100, 100) else "no table here"

    bboxes = [
        {"panel_id": "a", "x": 0, "y": 0, "width": 100, "height": 100},
        {"panel_id": "b", "x": 100, "y": 0, "width": 100, "height": 100},
        {"panel_id": "c", "x": 0, "y": 0, "width": 60, "height": 40},
    ]
    out = predict_panels(fake_predict, _image(), bboxes)

    assert seen == [(100, 100), (100, 100), (60, 40)]
    assert out["a"] == {"table": T1, "raw_output": f"{T1}\n\n{T2}", "extra_tables": 1}
    assert out["c"] == {"table": None, "raw_output": "no table here", "extra_tables": 0}


def test_predict_panels_filters_panel_ids_and_passes_bbox():
    seen = []

    def fake_predict(crop, bbox):
        seen.append((bbox["panel_id"], crop.size))
        return T1

    bboxes = [
        {"panel_id": "a", "x": 0, "y": 0, "width": 100, "height": 100},
        {"panel_id": "b", "x": 100, "y": 0, "width": 80, "height": 50},
    ]
    out = predict_panels(fake_predict, _image(), bboxes, panel_ids=["b"])

    assert seen == [("b", (80, 50))]
    assert list(out.keys()) == ["b"]
    assert out["b"]["table"] == T1


def test_merge_panel_predictions_crop_with_whole_fallback():
    crop_preds = [
        {"sample_id": "fig1", "data_extraction": {"a": T1}},
        {"sample_id": "fig2", "data_extraction": {"a": ""}},
    ]
    whole_preds = [
        {"sample_id": "fig1", "data_extraction": {"a": T3, "b": T2}},
        {"sample_id": "fig2", "data_extraction": {"a": T3}},
        {"sample_id": "fig3", "data_extraction": {"a": T2}},
    ]

    merged = merge_panel_predictions(crop_preds, whole_preds)
    by_id = {m["sample_id"]: m["data_extraction"] for m in merged}

    # Crop wins on fig1/a; whole-figure fills missing fig1/b (e.g. missing bbox)
    assert by_id["fig1"] == {"a": T1, "b": T2}
    # Empty crop on fig2/a falls back to whole-figure
    assert by_id["fig2"] == {"a": T3}
    # Sample missing entirely from crop_preds is preserved from fallback
    assert by_id["fig3"] == {"a": T2}


def test_merge_panel_predictions_hybrid_whole_primary():
    whole_preds = [
        {"sample_id": "fig1", "data_extraction": {"a": T1}},
    ]
    crop_preds = [
        {"sample_id": "fig1", "data_extraction": {"a": T3, "b": T2}},
    ]

    merged = merge_panel_predictions(whole_preds, crop_preds)
    assert merged == [{"sample_id": "fig1", "data_extraction": {"a": T1, "b": T2}}]


def test_build_panel_context_figure_and_panel_scoped():
    rec = {
        "source_title": "ALD of Al2O3",
        "subdomain": "atomic_layer_deposition",
        "classification": [
            {"panel_id": "a", "label": "line chart"},
            {"panel_id": "b", "label": "scatter plot"},
        ],
        "caption": "Fig 1. (a) Thickness vs cycles. (b) Roughness.",
    }
    fig_ctx = build_panel_context(rec)
    assert "- Paper Title: ALD of Al2O3" in fig_ctx
    assert "- Domain: Atomic Layer Deposition" in fig_ctx
    assert "- Figure Type: line chart, scatter plot" in fig_ctx
    assert "- Figure Caption: Fig 1." in fig_ctx

    panel_b_ctx = build_panel_context(rec, panel_id="b")
    assert "- Figure Type: scatter plot" in panel_b_ctx
    assert "line chart" not in panel_b_ctx

    # Unknown panel falls back to all figure types
    panel_z_ctx = build_panel_context(rec, panel_id="z")
    assert "- Figure Type: line chart, scatter plot" in panel_z_ctx
