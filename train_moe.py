"""
CLI tool for training a Mixture-of-Experts LoRA adapter on a chosen dataset.
"""

import os

import click
from peft import prepare_model_for_kbit_training

from src.data.collator import QwenVLDataCollator
from src.data.dataset import SciImageTableDataset
from src.models.loader import load_model_and_processor
from src.models.moe_lora import add_moe_lora
from src.training.moe_trainer import MoETrainer
from src.training.trainer import LazyMultimodalDataset, build_training_arguments
from src.utils.config import load_config
from src.utils.logging import setup_logger

logger = setup_logger("train_moe")

DATASETS = ["processed", "augmented", "synthetic", "syntheticHard", "synthetic_two_graphics"]
VAL_FILE = "data/processed/val.jsonl"
NON_REENTRANT = {"use_reentrant": False}


def build_dataset(data_path: str, data_cfg: dict) -> SciImageTableDataset:
    return SciImageTableDataset(
        data_path=data_path,
        image_dir=os.path.dirname(data_path),
        system_prompt=data_cfg["system_prompt"],
        max_image_resolution=data_cfg["max_image_resolution"],
    )


@click.command()
@click.option("--dataset", type=click.Choice(DATASETS), default="processed", help="Folder under data/ to train on.")
@click.option("--config", default="configs/training/train_qwen2_5_vl_3b_moe.yaml", help="MoE training configuration YAML.")
def main(dataset: str, config: str):
    cfg = load_config(config)
    cfg["experiment_name"] = f"qwen2_5_vl_3b_moe_{dataset}"
    cfg["training"]["output_dir"] = f"outputs/checkpoints/moe_{dataset}"
    data_cfg = cfg["data"]
    moe_cfg = cfg["moe"]

    train_dataset = build_dataset(f"data/{dataset}/train.jsonl", data_cfg)
    eval_dataset = build_dataset(VAL_FILE, data_cfg)
    logger.info(f"Dataset '{dataset}': {len(train_dataset)} train / {len(eval_dataset)} val samples.")

    model, processor = load_model_and_processor(cfg, is_training=True)
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs=NON_REENTRANT)
    moe_layers = add_moe_lora(model, moe_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Added {len(moe_layers)} MoE-LoRA layers ({trainable:,} trainable parameters).")

    training_args = build_training_arguments(cfg)
    training_args.gradient_checkpointing_kwargs = NON_REENTRANT

    max_table_chars = data_cfg["max_table_chars"]
    trainer = MoETrainer(
        model=model,
        args=training_args,
        train_dataset=LazyMultimodalDataset(train_dataset, max_table_chars=max_table_chars),
        eval_dataset=LazyMultimodalDataset(eval_dataset, max_table_chars=max_table_chars),
        data_collator=QwenVLDataCollator(processor=processor),
        moe_cfg=moe_cfg,
    )
    trainer.train()

    final_dir = os.path.join(training_args.output_dir, "final_adapter")
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)
    logger.info(f"MoE adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
