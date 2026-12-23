"""
CLI tool for training/fine-tuning Vision-Language Models on Sci-Image dataset.
"""

import os
import click
from src.utils.config import load_config, merge_configs
from src.utils.logging import setup_logger
from src.models.loader import load_model_and_processor
from src.data.dataset import SciImageTableDataset
from src.training.trainer import SciImageTableTrainer

logger = setup_logger("train")


@click.command()
@click.option("--config", default="configs/default.yaml", help="Path to base configuration YAML.")
@click.option("--model-config", default=None, help="Optional model override configuration YAML.")
@click.option("--training-config", default=None, help="Optional training override configuration YAML.")
@click.option("--seed", default=None, type=int, help="Optional random seed override (seeds Python, NumPy, PyTorch, LoRA init, and DataLoader).")
@click.option("--output-dir", default=None, help="Optional training.output_dir override.")
@click.option("--init-adapter", default=None, help="Optional pretrained LoRA adapter path to initialize trainable weights from (2-stage fine-tuning).")
def main(config: str, model_config: str, training_config: str, seed: int, output_dir: str, init_adapter: str):
    """Fine-tunes a Vision-Language Model on Sci-Image Task 2."""
    from transformers import set_seed

    cfg = load_config(config)

    if model_config:
        cfg = merge_configs(cfg, load_config(model_config))
    if training_config:
        cfg = merge_configs(cfg, load_config(training_config))
    if seed is not None:
        cfg["seed"] = int(seed)
    if output_dir is not None:
        cfg.setdefault("training", {})["output_dir"] = output_dir

    run_seed = int(cfg.get("seed", 42))
    set_seed(run_seed)
    logger.info(
        f"Loaded configuration for experiment: {cfg.get('experiment_name')} "
        f"(seed={run_seed}, output_dir={cfg.get('training', {}).get('output_dir')})"
    )

    # Load datasets (Real + Full Extra Synthetic + Optional Sampled Synthetic + Double-Table Augmentation)
    data_cfg = cfg.get("data", {})
    max_res = data_cfg.get("max_image_resolution", 280)
    extra_train_paths = []

    raw_full_extra = data_cfg.get("extra_train_files") or []
    if isinstance(raw_full_extra, str):
        full_extra_paths = [raw_full_extra]
    else:
        full_extra_paths = [p for p in raw_full_extra if p]
    for p in full_extra_paths:
        logger.info(f"Including full extra training dataset (100%): {p}")

    synth_train_file = data_cfg.get("synthetic_train_file")
    if synth_train_file:
        if not os.path.exists(synth_train_file):
            raise FileNotFoundError(
                f"Synthetic train file not found: {synth_train_file}. "
                "Generate it with scripts/generate_synthetic_v3.py (see docs/guia_dados_sinteticos)."
            )
        extra_train_paths.append(synth_train_file)
        logger.info(f"Including sampled synthetic training dataset: {synth_train_file}")

    double_aug_prob = float(data_cfg.get("double_table_aug_prob", 0.02))
    synth_ratio_raw = data_cfg.get("synthetic_sample_ratio", 0.02)
    synth_sample_ratio = float(synth_ratio_raw) if synth_ratio_raw is not None else None
    synth_max_raw = data_cfg.get("synthetic_max_samples")
    synth_max_samples = int(synth_max_raw) if synth_max_raw is not None else None
    synth_sampling_mode = str(data_cfg.get("synthetic_sampling_mode", "priority"))
    train_dataset = SciImageTableDataset(
        data_path=data_cfg.get("train_file", "data/processed/train.jsonl"),
        image_dir=data_cfg.get("image_folder"),
        system_prompt=data_cfg.get("system_prompt"),
        max_image_resolution=max_res,
        extra_data_paths=extra_train_paths,
        extra_sample_ratio=synth_sample_ratio,
        extra_max_samples=synth_max_samples,
        extra_sampling_mode=synth_sampling_mode,
        full_extra_data_paths=full_extra_paths,
        double_table_aug_prob=double_aug_prob,
        seed=run_seed,
    )
    logger.info(
        f"Loaded {len(train_dataset)} total training samples "
        f"(full_extra_sources={len(full_extra_paths)}, sampled_extra_sources={len(extra_train_paths)}, "
        f"synth_ratio={synth_sample_ratio}, synth_max={synth_max_samples}, sampling_mode={synth_sampling_mode}, "
        f"double_table_aug_prob={double_aug_prob:.0%}, seed={run_seed})."
    )

    eval_dataset = None
    val_file = data_cfg.get("val_file", "data/processed/val.jsonl")
    if val_file:
        try:
            eval_dataset = SciImageTableDataset(
                data_path=val_file,
                image_dir=data_cfg.get("image_folder"),
                system_prompt=data_cfg.get("system_prompt"),
                max_image_resolution=max_res,
                double_table_aug_prob=0.0,
            )
            logger.info(f"Loaded {len(eval_dataset)} validation samples.")
        except FileNotFoundError:
            logger.warning(f"Validation file {val_file} not found. Skipping eval dataset.")

    # Load model and processor (optionally initializing trainable LoRA weights from a Stage-1 adapter)
    init_adapter_path = init_adapter or cfg.get("model", {}).get("init_adapter_path")
    if init_adapter_path:
        if not os.path.exists(init_adapter_path):
            raise FileNotFoundError(f"Initial LoRA adapter not found: {init_adapter_path}")
        logger.info(f"Initializing trainable LoRA adapter from: {init_adapter_path}")
    model, processor = load_model_and_processor(cfg, is_training=True, adapter_path=init_adapter_path)

    # Initialize and run trainer
    trainer = SciImageTableTrainer(
        model=model,
        processor=processor,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        cfg=cfg
    )

    trainer.train()
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
