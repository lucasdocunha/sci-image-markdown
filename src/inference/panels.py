"""
Per-panel inference: each panel of a figure is cropped by its bbox and predicted alone,
with helpers for panel-scoped context building and merging per-panel with whole-figure predictions.
"""

import inspect
from typing import Callable, Collection, Dict, List, Optional

from PIL import Image

from ..analysis.convert import split_tables


def crop_panel(image: Image.Image, bbox: dict) -> Image.Image:
    """Crops a panel by its bbox, clamped to the image."""
    left = max(0, bbox["x"])
    top = max(0, bbox["y"])
    right = min(image.width, bbox["x"] + bbox["width"])
    bottom = min(image.height, bbox["y"] + bbox["height"])
    return image.crop((left, top, right, bottom))


def _accepts_two_args(fn: Callable) -> bool:
    """Returns True when `fn` can be invoked as `fn(crop, bbox)`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    return has_varargs or len(positional) >= 2


def predict_panels(
    predict: Callable,
    image: Image.Image,
    bboxes: List[dict],
    panel_ids: Optional[Collection[str]] = None,
) -> Dict[str, dict]:
    """Runs `predict` on every selected panel crop; keeps the first table of each output.

    `predict` may accept `(crop,)` or `(crop, bbox)`.
    When `panel_ids` is provided, only bboxes whose `panel_id` is in `panel_ids` are predicted.
    """
    selected = set(panel_ids) if panel_ids is not None else None
    pass_bbox = _accepts_two_args(predict)
    results: Dict[str, dict] = {}
    for bbox in bboxes:
        pid = bbox["panel_id"]
        if selected is not None and pid not in selected:
            continue
        crop = crop_panel(image, bbox)
        raw_output = predict(crop, bbox) if pass_bbox else predict(crop)
        tables = split_tables(raw_output)
        results[pid] = {
            "table": tables[0] if tables else None,
            "raw_output": raw_output,
            "extra_tables": max(0, len(tables) - 1),
        }
    return results


def build_panel_context(record: dict, panel_id: Optional[str] = None) -> str:
    """Builds the VLMinators-style article context string from a metadata record.

    When `panel_id` is provided, filters `classification` labels to that specific panel
    (falling back to all unique figure labels if the panel has no dedicated classification entry).
    """
    title = str(record.get("source_title") or "").strip()
    caption = str(record.get("caption") or "").strip()
    subdomain = str(record.get("subdomain") or "").replace("_", " ").title().strip()

    classifications = record.get("classification") or []
    panel_classes: List[str] = []
    all_classes: List[str] = []
    for c in classifications:
        if isinstance(c, dict) and "label" in c:
            label = str(c["label"]).strip()
            if label:
                all_classes.append(label)
                if panel_id is not None and c.get("panel_id") == panel_id:
                    panel_classes.append(label)
        elif isinstance(c, str) and c.strip():
            all_classes.append(c.strip())

    chosen_classes = panel_classes if panel_classes else all_classes
    fig_types = ", ".join(dict.fromkeys(chosen_classes)).strip()

    parts: List[str] = []
    if title:
        parts.append(f"- Paper Title: {title}")
    if subdomain:
        parts.append(f"- Domain: {subdomain}")
    if fig_types:
        parts.append(f"- Figure Type: {fig_types}")
    if caption:
        parts.append(f"- Figure Caption: {caption}")
    return "\n".join(parts)


def merge_panel_predictions(primary: List[dict], fallback: List[dict]) -> List[dict]:
    """Merges two official-format prediction lists (`sample_id` -> `data_extraction`).

    Keeps every non-empty panel table from `primary` and fills any missing or empty panel
    from `fallback`. Works for both:
      - crop + whole fallback: `merge_panel_predictions(crop_preds, whole_preds)`
      - hybrid (whole + crop on missing panels): `merge_panel_predictions(whole_preds, crop_preds)`
    """
    order: List[str] = []
    merged: Dict[str, Dict[str, str]] = {}

    for rec in primary:
        sid = rec["sample_id"]
        if sid not in merged:
            order.append(sid)
            merged[sid] = {}
        for pid, tbl in (rec.get("data_extraction") or {}).items():
            if tbl and str(tbl).strip():
                merged[sid][pid] = tbl

    for rec in fallback:
        sid = rec["sample_id"]
        if sid not in merged:
            order.append(sid)
            merged[sid] = {}
        for pid, tbl in (rec.get("data_extraction") or {}).items():
            if (not merged[sid].get(pid)) and tbl and str(tbl).strip():
                merged[sid][pid] = tbl

    return [{"sample_id": sid, "data_extraction": merged[sid]} for sid in order]
