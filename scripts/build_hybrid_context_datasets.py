#!/usr/bin/env python3
"""
Builds the two auxiliary training datasets with aligned VLMinators-style context:
1. Multi-panel BBox crops from `data/raw/train_metadata.jsonl`
   -> `data/processed/train_panel_crops/train_with_context.jsonl` (+ `images/*.jpg`)
2. Synthetic 324 dataset (`data/synthetic_270/train.jsonl`) enriched with aligned
   synthetic context (`Paper Title`, `Domain`, `Figure Type`, `Figure Caption`)
   derived strictly from sample IDs and table headers (zero cell-value leakage)
   -> `data/synthetic_270/train_with_context.jsonl`
"""

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.panels import build_panel_context, crop_panel
from src.utils.io import read_jsonl, write_jsonl


_NUM_CLEAN_RE = re.compile(r"[^\d.\-+eE]")
_FIG_NUM_RE = re.compile(r"(?:fig|figure)_(\d+)", re.IGNORECASE)
_SAFE_PID_RE = re.compile(r"[^A-Za-z0-9_.-]+")

_SPECTRA_KEYWORDS = (
    "2θ",
    "2theta",
    "binding energy",
    "wavenumber",
    "raman",
    "wavelength",
    "cm-1",
    "cm⁻¹",
    "photon energy",
    "kinetic energy",
    "m/z",
)
_MULTI_AXIS_KEYWORDS = ("left axis", "right axis", "secondary axis")
_REACTION_ENERGY_KEYWORDS = (
    "pathway",
    "reaction coordinate",
    "activation energy",
    "transition state",
    "energy barrier",
)
_MOLECULAR_KEYWORDS = (
    "precursor molecule",
    "bond length",
    "bond angle",
    "adsorption energy",
    "adsorption site",
    "half-reaction",
    "surface reaction",
    "molecular weight",
    "formula",
)
_IMAGE_PANEL_KEYWORDS = ("scale bar", "micrograph", "sem ", "tem ", "afm ")
_CONCEPTUAL_KEYWORDS = (
    "bandgap",
    "fermi level",
    "cbm",
    "vbm",
    "active line",
    "typical time",
    "component",
    "mechanism",
)
_LONG_SERIES_H0 = {"series", "substrate", "sample", "film", "material", "precursor"}
_X_AXIS_HINTS = ("cycle", "thickness", "temperature", "time", "dose", "pressure", "energy", "flow", "power", "ratio")
_Y_AXIS_HINTS = ("thickness", "resistivity", "density", "growth", "etch", "rate", "loss", "removal", "gpc", "epc", "nm", "å", "µω", "g/cm")


def parse_markdown_headers_and_numeric_x(table: str) -> Tuple[List[str], bool]:
    """Extracts table column headers and detects whether the first data cell is numeric."""
    lines = [ln.strip() for ln in str(table or "").strip().splitlines() if ln.strip().startswith("|")]
    if not lines:
        return [], False

    headers = [c.strip() for c in lines[0].strip("|").split("|") if c.strip()]
    first_col_is_numeric = False

    # Find first non-separator data row
    for ln in lines[1:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if not cells:
            continue
        if all(set(c.replace(" ", "")) <= {"-", ":"} and "-" in c for c in cells if c):
            continue
        c0 = cells[0]
        cleaned = _NUM_CLEAN_RE.sub("", c0)
        if cleaned:
            try:
                float(cleaned)
                first_col_is_numeric = True
            except ValueError:
                first_col_is_numeric = False
        break

    return headers, first_col_is_numeric


def infer_figure_type(headers: List[str], first_col_is_numeric: bool) -> str:
    """Maps table header structure into official Sci-ImageMiner Figure Type labels."""
    if not headers:
        return "line chart"

    h0 = headers[0].lower().strip()
    joined = " ".join(headers).lower()
    n_cols = len(headers)

    if any(k in h0 or k in joined for k in _SPECTRA_KEYWORDS):
        return "multi spectra chart" if n_cols >= 3 else "spectra chart"

    if any(k in joined for k in _MULTI_AXIS_KEYWORDS):
        return "multi-axis chart"

    if any(k in joined for k in _REACTION_ENERGY_KEYWORDS) or (h0 == "species" and "ev" in joined):
        return "reaction energy profile diagram"

    if any(k in joined for k in _MOLECULAR_KEYWORDS):
        return "molecular structure diagram"

    if any(k in joined for k in _IMAGE_PANEL_KEYWORDS) or (h0 == "panel" and "technique" in joined):
        return "image panel"

    if any(k in joined for k in _CONCEPTUAL_KEYWORDS) or (
        h0 in ("stage", "step") and any(k in joined for k in ("process", "condition", "duration", "active"))
    ):
        return "conceptual diagram"

    if not first_col_is_numeric:
        if h0 in _LONG_SERIES_H0 and n_cols >= 3:
            h1 = headers[1].lower()
            h2 = headers[2].lower()
            if any(hint in h1 for hint in _X_AXIS_HINTS) and any(hint in h2 for hint in _Y_AXIS_HINTS):
                return "multiple line chart"
        return "bar chart"

    return "multiple line chart" if n_cols >= 3 else "line chart"


def parse_domain_and_figure_label(sample_id: str) -> Tuple[str, str]:
    """Parses scientific domain and figure label (e.g., 'Fig. 11') from a synthetic sample ID."""
    parts = str(sample_id or "").split("__")
    raw_sub = parts[1] if len(parts) >= 2 else ""
    if raw_sub:
        domain = raw_sub.replace("_", " ").title().strip()
    else:
        domain = "Materials Science"

    match = _FIG_NUM_RE.search(str(sample_id or ""))
    fig_label = f"Fig. {match.group(1)}" if match else "Fig."
    return domain, fig_label


def _format_header_list(items: List[str]) -> str:
    clean = [x.strip() for x in items if x and x.strip()]
    if not clean:
        return "experimental parameters"
    if len(clean) == 1:
        return clean[0]
    if len(clean) == 2:
        return f"{clean[0]} and {clean[1]}"
    return f"{', '.join(clean[:-1])}, and {clean[-1]}"


def build_synthetic_context_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Returns a copy of a synthetic record enriched with VLMinators-style context from ID + headers only."""
    out = dict(rec)
    sample_id = str(rec.get("id") or "")
    table = str(rec.get("table") or rec.get("markdown") or "")

    domain, fig_label = parse_domain_and_figure_label(sample_id)
    headers, first_col_is_numeric = parse_markdown_headers_and_numeric_x(table)
    fig_type = infer_figure_type(headers, first_col_is_numeric)

    if len(headers) >= 2:
        x_hdr = headers[0]
        y_summary = _format_header_list(headers[1:5])
        title = f"Experimental {domain.lower()} analysis of {y_summary} as a function of {x_hdr}"
        caption = f"{fig_label}. {fig_type.capitalize()} illustrating {y_summary} versus {x_hdr} in {domain.lower()}."
    elif len(headers) == 1:
        title = f"Experimental {domain.lower()} study of {headers[0]}"
        caption = f"{fig_label}. {fig_type.capitalize()} summarizing {headers[0]} in {domain.lower()}."
    else:
        title = f"Experimental {domain.lower()} characterization study"
        caption = f"{fig_label}. {fig_type.capitalize()} presenting {domain.lower()} experimental results."

    context = "\n".join([
        f"- Paper Title: {title}",
        f"- Domain: {domain}",
        f"- Figure Type: {fig_type}",
        f"- Figure Caption: {caption}",
    ])

    out["context"] = context
    out["title"] = title
    out["figure_type"] = fig_type
    out["subdomain"] = domain
    out["caption"] = caption
    return out


def build_synthetic_with_context(
    src_jsonl: str = "data/synthetic_270/train.jsonl",
    dst_jsonl: str = "data/synthetic_270/train_with_context.jsonl",
) -> List[Dict[str, Any]]:
    """Enriches all records in `src_jsonl` with aligned synthetic context and writes `dst_jsonl`."""
    rows = read_jsonl(src_jsonl)
    enriched = [build_synthetic_context_record(r) for r in rows]
    os.makedirs(os.path.dirname(os.path.abspath(dst_jsonl)), exist_ok=True)
    write_jsonl(enriched, dst_jsonl)
    return enriched


def _collect_ids(metadata_paths: List[str]) -> Set[str]:
    ids: Set[str] = set()
    for p in metadata_paths:
        if p and os.path.exists(p):
            for rec in read_jsonl(p):
                if rec.get("id"):
                    ids.add(str(rec["id"]))
                if rec.get("sample_id"):
                    ids.add(str(rec["sample_id"]))
    return ids


def build_train_panel_crops(
    train_metadata_path: str = "data/raw/train_metadata.jsonl",
    image_root: str = "data/raw",
    out_dir: str = "data/processed/train_panel_crops",
    forbidden_metadata_paths: Optional[List[str]] = None,
    min_crop_size: int = 10,
    jpeg_quality: int = 95,
) -> List[Dict[str, Any]]:
    """Crops individual panels from multi-panel training figures with panel-scoped context."""
    if forbidden_metadata_paths is None:
        forbidden_metadata_paths = [
            "data/raw/validation_metadata.jsonl",
            "data/raw/test_metadata.jsonl",
        ]
    forbidden_ids = _collect_ids(forbidden_metadata_paths)

    out_path = Path(out_dir)
    img_out_dir = out_path / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)

    train_records = read_jsonl(train_metadata_path)
    crop_records: List[Dict[str, Any]] = []

    for rec in train_records:
        fig_id = str(rec.get("id") or rec.get("sample_id") or "").strip()
        if not fig_id:
            continue
        if fig_id in forbidden_ids or str(rec.get("sample_id") or "") in forbidden_ids:
            raise ValueError(f"Leakage guard triggered: {fig_id} appears in validation/test metadata!")

        gt_panels = [
            d for d in (rec.get("data_extraction") or [])
            if isinstance(d, dict) and (d.get("data") or "").strip()
        ]
        # Only crop multi-panel figures; single-panel whole figures already exist in train_with_context.jsonl
        if len(gt_panels) <= 1:
            continue

        bbox_by_pid = {
            str(b["panel_id"]): b
            for b in (rec.get("bbox") or [])
            if isinstance(b, dict) and b.get("panel_id") is not None
        }
        if not bbox_by_pid:
            continue

        file_name = rec.get("file_name") or ""
        img_path = os.path.join(image_root, file_name)
        if not os.path.exists(img_path):
            fallback = os.path.join(image_root, "images", os.path.basename(file_name))
            if os.path.exists(fallback):
                img_path = fallback
            else:
                raise FileNotFoundError(f"Training image not found for {fig_id}: {img_path}")

        with Image.open(img_path) as raw_img:
            image = raw_img.convert("RGB")
            for panel in gt_panels:
                pid = str(panel.get("panel_id") or "").strip()
                bbox = bbox_by_pid.get(pid)
                if not bbox:
                    continue

                cropped = crop_panel(image, bbox)
                if cropped.width < min_crop_size or cropped.height < min_crop_size:
                    continue

                safe_pid = _SAFE_PID_RE.sub("_", pid).strip("_") or "panel"
                crop_id = f"{fig_id}__panel_{safe_pid}"
                rel_img = os.path.join("images", f"{crop_id}.jpg")
                abs_img = out_path / rel_img
                cropped.save(abs_img, format="JPEG", quality=jpeg_quality)

                panel_ctx = build_panel_context(rec, panel_id=pid)
                caption = str(rec.get("caption") or "").strip()

                crop_records.append({
                    "id": crop_id,
                    "image": rel_img,
                    "table": str(panel["data"]).strip(),
                    "context": panel_ctx,
                    "caption": caption,
                    "metadata": {
                        "source_figure_id": fig_id,
                        "panel_id": pid,
                        "bbox": bbox,
                    },
                })

    dst_jsonl = str(out_path / "train_with_context.jsonl")
    write_jsonl(crop_records, dst_jsonl)
    return crop_records


def main() -> None:
    print("=== [1/2] Building real multi-panel BBox crops with panel-scoped context ===")
    crops = build_train_panel_crops()
    print(f"Saved {len(crops)} multi-panel crop samples to data/processed/train_panel_crops/train_with_context.jsonl")

    print("=== [2/2] Building synthetic_270 (324 samples) with aligned synthetic context ===")
    synth = build_synthetic_with_context()
    print(f"Saved {len(synth)} synthetic context samples to data/synthetic_270/train_with_context.jsonl")


if __name__ == "__main__":
    main()
