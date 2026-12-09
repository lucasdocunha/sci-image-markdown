"""
CLI tool for evaluating a trained MoE-LoRA adapter on a chosen test split.
"""

import json
import os

import click
import torch
from tqdm import tqdm

from src.data.dataset import SciImageTableDataset
from src.metrics.evaluator import TableExtractionEvaluator
from src.metrics.table_parser import extract_markdown_table_block, parse_markdown_to_dataframe
from src.models.loader import load_model_and_processor
from src.models.moe_lora import load_moe_adapter
from src.models.qwen_vl import QwenVLTableExtractor
from src.utils.config import load_config
from src.utils.io import write_jsonl
from src.utils.logging import setup_logger

logger = setup_logger("evaluate_moe")

TEST_DATASETS = ["processed", "augmented", "synthetic", "syntheticHard"]


@click.command()
@click.option("--adapter-path", required=True, help="Folder with moe_adapter.pt and moe_config.json.")
@click.option("--dataset", type=click.Choice(TEST_DATASETS), default="processed", help="Folder under data/ whose test split is evaluated.")
@click.option("--config", default="configs/training/train_qwen2_5_vl_3b_moe.yaml", help="MoE configuration YAML.")
@click.option("--output-dir", required=True, help="Where report.json and predictions.jsonl are written.")
def main(adapter_path: str, dataset: str, config: str, output_dir: str):
    cfg = load_config(config)
    data_cfg = cfg["data"]
    eval_cfg = cfg["evaluation"]

    test_file = f"data/{dataset}/test.jsonl"
    test_dataset = SciImageTableDataset(
        data_path=test_file,
        image_dir=os.path.dirname(test_file),
        system_prompt=data_cfg["system_prompt"],
        max_image_resolution=data_cfg["max_image_resolution"],
    )

    model, processor = load_model_and_processor(cfg, is_training=False)
    load_moe_adapter(model, adapter_path)
    model.eval()

    extractor = QwenVLTableExtractor(
        model=model,
        processor=processor,
        system_prompt=data_cfg["system_prompt"],
        max_new_tokens=eval_cfg["max_new_tokens"],
        temperature=eval_cfg["temperature"],
    )

    predictions, ground_truths, records = [], [], []
    with torch.inference_mode():
        for idx in tqdm(range(len(test_dataset)), desc=f"Evaluating MoE on {dataset}", unit="sample"):
            sample = test_dataset[idx]
            raw_output = extractor.predict(sample["image"])
            table = extract_markdown_table_block(raw_output) or raw_output
            _, is_valid = parse_markdown_to_dataframe(table)

            predictions.append(table)
            ground_truths.append(sample["table"])
            records.append({
                "index": idx,
                "image": sample["image_path"],
                "ground_truth": sample["table"],
                "markdown_table": table,
                "is_valid_table": is_valid,
            })

    evaluator = TableExtractionEvaluator(rel_tol=eval_cfg["numerical_relative_tolerance"])
    results = evaluator.evaluate_batch(predictions, ground_truths)
    for metric, value in results.items():
        logger.info(f"{metric}: {value:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    write_jsonl(records, os.path.join(output_dir, "predictions.jsonl"))
    logger.info(f"Report and predictions saved to {output_dir}")


if __name__ == "__main__":
    main()
