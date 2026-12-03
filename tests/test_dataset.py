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
