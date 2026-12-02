"""
Per-panel inference: each panel of a figure is cropped by its bbox and predicted alone.
"""

from typing import Callable, Dict, List

from PIL import Image

from ..analysis.convert import split_tables


def crop_panel(image: Image.Image, bbox: dict) -> Image.Image:
    """Crops a panel by its bbox, clamped to the image."""
    left = max(0, bbox["x"])
    top = max(0, bbox["y"])
    right = min(image.width, bbox["x"] + bbox["width"])
    bottom = min(image.height, bbox["y"] + bbox["height"])
    return image.crop((left, top, right, bottom))


def predict_panels(
    predict: Callable[[Image.Image], str],
    image: Image.Image,
    bboxes: List[dict],
) -> Dict[str, dict]:
    """Runs `predict` on every panel crop; keeps the first table of each output."""
    results = {}
    for bbox in bboxes:
        raw_output = predict(crop_panel(image, bbox))
        tables = split_tables(raw_output)
        results[bbox["panel_id"]] = {
            "table": tables[0] if tables else None,
            "raw_output": raw_output,
            "extra_tables": max(0, len(tables) - 1),
        }
    return results
