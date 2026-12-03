"""
CLI tool for per-panel inference: crops panels by their metadata bbox, predicts each
crop alone and writes the merged predictions in the official submission format.

Supports:
  - `--mode crop`: crops every panel bbox; if `--whole-predictions` is provided, uses whole-figure
    predictions as fallback for panels missing a bbox or without a crop table.
  - `--mode hybrid`: requires `--whole-predictions`; keeps all existing whole-figure tables and
    crops only panels that are missing a table.

Score the output with:
  analyze_errors.py --metadata <meta> --official-predictions <out-dir>/predictions_official.jsonl
"""

import json
import os
from typing import Dict, List, Optional

import click
from PIL import Image

from src.analysis.convert import to_official_predictions
from src.analysis.reference import load_panels
from src.inference.panels import build_panel_context, merge_panel_predictions, predict_panels
from src.utils.config import load_config, merge_configs
from src.utils.io import read_jsonl, write_jsonl
from src.utils.logging import setup_logger

logger = setup_logger("evaluate_panels")


def _has_ground_truth(record: dict) -> bool:
    return any((d.get("data") or "").strip() for d in (record.get("data_extraction") or []))


def _load_whole_as_official(path: str, metadata: str) -> List[dict]:
    """Loads whole-figure predictions in either official submission or repo predictions.jsonl format."""
    rows = read_jsonl(path)
    if not rows:
        return []
    if "data_extraction" in rows[0] and "sample_id" in rows[0]:
        return rows
    panels = load_panels(metadata)
    official, _ = to_official_predictions(rows, panels)
    return official


@click.command()
@click.option("--config", default="configs/default.yaml", help="Path to base configuration YAML.")
@click.option("--model-config", default=None, help="Optional model override configuration YAML.")
@click.option("--training-config", default=None, help="Optional training/data override configuration YAML.")
@click.option("--metadata", default="data/raw/validation_metadata.jsonl", help="HF metadata.jsonl with the bbox of every panel.")
@click.option("--image-root", default="data/raw", help="Folder the metadata file_name is relative to.")
@click.option("--adapter-path", default=None, help="Optional path to trained PEFT LoRA adapter.")
@click.option("--out-dir", required=True, help="Directory for panel_predictions.jsonl and predictions_official.jsonl.")
@click.option("--max-samples", default=None, type=int, help="Optional maximum number of figures.")
@click.option(
    "--mode",
    default="crop",
    type=click.Choice(["crop", "hybrid"], case_sensitive=False),
    help="crop = crop all bboxes (with optional fallback); hybrid = crop only panels missing in --whole-predictions.",
)
@click.option(
    "--whole-predictions",
    default=None,
    help="Whole-figure predictions (official_predictions.jsonl or evaluate.py predictions.jsonl) for fallback or hybrid mode.",
)
@click.option(
    "--context-mode",
    default="auto",
    type=click.Choice(["auto", "context", "caption", "none"], case_sensitive=False),
    help="Context/caption injection mode for cropped panels.",
)
@click.option(
    "--panel-context/--no-panel-context",
    default=False,
    help="When context is enabled, scope Figure Type to the cropped panel_id instead of all panels.",
)
def main(
    config: str,
    model_config: Optional[str],
    training_config: Optional[str],
    metadata: str,
    image_root: str,
    adapter_path: Optional[str],
    out_dir: str,
    max_samples: Optional[int],
    mode: str,
    whole_predictions: Optional[str],
    context_mode: str,
    panel_context: bool,
):
    """Predicts one table per panel crop for every figure with ground truth."""
    import torch
    from tqdm import tqdm

    from src.inference.predictor import TablePredictor

    mode = mode.lower()
    if mode == "hybrid" and not whole_predictions:
        raise click.UsageError("--mode hybrid requires --whole-predictions.")

    cfg = load_config(config)
    for override in (model_config, training_config):
        if override:
            cfg = merge_configs(cfg, load_config(override))
    cfg.setdefault("data", {})["context_mode"] = context_mode

    records = [r for r in read_jsonl(metadata) if _has_ground_truth(r) and r.get("bbox")]
    if max_samples:
        records = records[:max_samples]

    whole_official: List[dict] = []
    whole_by_sample: Dict[str, Dict[str, str]] = {}
    if whole_predictions:
        whole_official = _load_whole_as_official(whole_predictions, metadata)
        whole_by_sample = {
            row["sample_id"]: row.get("data_extraction") or {}
            for row in whole_official
        }
        logger.info(f"Loaded whole-figure predictions for {len(whole_official)} figures from {whole_predictions}")

    os.makedirs(out_dir, exist_ok=True)
    panel_file = os.path.join(out_dir, "panel_predictions.jsonl")
    # Appending lets an interrupted run resume where it stopped.
    done = read_jsonl(panel_file) if os.path.exists(panel_file) else []
    done_ids = {d["sample_id"] for d in done}

    # Determine which figures/panels actually need inference
    work_items = []
    total_panels_to_crop = 0
    for rec in records:
        sid = rec["sample_id"]
        if sid in done_ids:
            continue
        if mode == "hybrid":
            existing = whole_by_sample.get(sid, {})
            missing_pids = [
                b["panel_id"]
                for b in rec["bbox"]
                if not (existing.get(b["panel_id"]) or "").strip()
            ]
            if not missing_pids:
                continue
            work_items.append((rec, missing_pids))
            total_panels_to_crop += len(missing_pids)
        else:
            work_items.append((rec, None))
            total_panels_to_crop += len(rec["bbox"])

    logger.info(
        f"Mode={mode}, context_mode={context_mode}, panel_context={panel_context} | "
        f"{len(records)} figures total, {len(done_ids)} already predicted, "
        f"{len(work_items)} figures ({total_panels_to_crop} panels) to run"
    )

    if work_items:
        predictor = TablePredictor(cfg, adapter_path=adapter_path)

        with open(panel_file, "a", encoding="utf-8") as handle, torch.inference_mode():
            for rec, target_pids in tqdm(work_items, unit="figure"):
                image = Image.open(os.path.join(image_root, rec["file_name"])).convert("RGB")
                fig_context = build_panel_context(rec) if context_mode in ("auto", "context") else None
                fig_caption = str(rec.get("caption") or "").strip() or None

                def _predict_one(crop, bbox):
                    ctx = (
                        build_panel_context(rec, panel_id=bbox["panel_id"])
                        if (panel_context and context_mode in ("auto", "context"))
                        else fig_context
                    )
                    return predictor.predict_image(
                        crop,
                        caption=fig_caption,
                        context=ctx,
                        sample_id=rec.get("id"),
                        context_mode=context_mode,
                    )["raw_output"]

                panels_out = predict_panels(_predict_one, image, rec["bbox"], panel_ids=target_pids)
                item = {"sample_id": rec["sample_id"], "panels": panels_out}
                done.append(item)
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                handle.flush()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    crop_official = [
        {
            "sample_id": d["sample_id"],
            "data_extraction": {pid: p["table"] for pid, p in d["panels"].items() if p["table"]},
        }
        for d in done
    ]

    if whole_official:
        if mode == "hybrid":
            official = merge_panel_predictions(whole_official, crop_official)
        else:
            official = merge_panel_predictions(crop_official, whole_official)
    else:
        official = crop_official

    write_jsonl(official, os.path.join(out_dir, "predictions_official.jsonl"))
    extra = sum(p["extra_tables"] for d in done for p in d["panels"].values())
    logger.info(f"Wrote {len(official)} figures to {out_dir} ({extra} extra tables dropped)")


if __name__ == "__main__":
    main()
