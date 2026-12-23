"""
Unit tests for data generation and dataset loading.
"""

import os
import shutil
import tempfile
import pytest
from PIL import Image

from prepare_data import create_synthetic_demo_data
from src.data.dataset import SciImageTableDataset
from src.data.preprocessor import format_qwen_vl_conversation


def test_synthetic_data_generation_and_loading():
    temp_dir = tempfile.mkdtemp()
    try:
        create_synthetic_demo_data(temp_dir, num_samples=6)

        train_path = os.path.join(temp_dir, "train.jsonl")
        assert os.path.exists(train_path)

        dataset = SciImageTableDataset(data_path=train_path)
        assert len(dataset) > 0

        sample = dataset[0]
        assert "image" in sample
        assert isinstance(sample["image"], Image.Image)
        assert "table" in sample
        assert "|" in sample["table"]

        # Test preprocessor conversation formatting
        messages = format_qwen_vl_conversation(sample["image"], sample["table"])
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"
        assert messages[2]["content"] == sample["table"].strip()

        # Test double-table augmentation (100% probability for deterministic verification)
        orig_w, orig_h = sample["image"].size
        aug_dataset = SciImageTableDataset(data_path=train_path, double_table_aug_prob=1.0, seed=42)
        aug_sample = aug_dataset[0]
        aug_w, aug_h = aug_sample["image"].size
        assert aug_w == orig_w
        assert aug_h == orig_h * 2 + 8
        assert "\n\n" in aug_sample["table"]
        assert aug_sample["metadata"].get("double_table_augmented") is True

        # Test combining extra_data_paths (e.g. real + synthetic)
        val_path = os.path.join(temp_dir, "val.jsonl")
        combined_dataset = SciImageTableDataset(
            data_path=train_path,
            extra_data_paths=[val_path],
            double_table_aug_prob=0.10,
            seed=42,
        )
        assert len(combined_dataset) > len(dataset)

        # Test full_extra_data_paths is NEVER subsampled by extra_sample_ratio
        val_len = len(SciImageTableDataset(data_path=val_path))
        full_extra_ds = SciImageTableDataset(
            data_path=train_path,
            extra_data_paths=[val_path],
            extra_sample_ratio=0.0,
            full_extra_data_paths=[val_path],
            seed=42,
        )
        assert len(full_extra_ds) == len(dataset) + val_len

    finally:
        shutil.rmtree(temp_dir)


def test_training_arguments_propagate_seed(tmp_path):
    pytest.importorskip("transformers")
    from src.training.trainer import build_training_arguments

    args = build_training_arguments({
        "seed": 2026,
        "training": {"output_dir": str(tmp_path / "out")},
    })
    assert args.seed == 2026
    assert args.data_seed == 2026


def test_stratified_synthetic_sampling_preserves_multipanel_and_types(tmp_path):
    import json

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img_path = img_dir / "dummy.jpg"
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(img_path)

    base_path = tmp_path / "base.jsonl"
    base_path.write_text(
        json.dumps({"id": "b1", "image": "images/dummy.jpg", "table": "| a | b |\n|---|---|\n| 1 | 2 |"}) + "\n",
        encoding="utf-8",
    )

    synth_rows = []
    for i in range(100):
        is_multi = i < 45
        ft = "stacked spectra chart" if i % 2 == 0 else "multi-axis chart"
        tbl = "| x | y |\n|---|---|\n| 1 | 2 |"
        if is_multi:
            tbl = f"{tbl}\n\n{tbl}"
        synth_rows.append({"id": f"s{i}", "image": "images/dummy.jpg", "table": tbl, "figure_type": ft})

    synth_path = tmp_path / "synth.jsonl"
    synth_path.write_text("\n".join(json.dumps(r) for r in synth_rows) + "\n", encoding="utf-8")

    ds = SciImageTableDataset(
        data_path=str(base_path),
        extra_data_paths=[str(synth_path)],
        extra_max_samples=20,
        extra_sampling_mode="stratified",
        seed=42,
    )
    assert len(ds) == 1 + 20
    extra = ds.records[1:]
    n_multi = sum(1 for r in extra if "\n\n|" in r["table"])
    assert n_multi == 9  # 45% of 20 = 9
    n_spectra = sum(1 for r in extra if r["figure_type"] == "stacked spectra chart")
    assert n_spectra == 10  # 50% of 20 = 10
