#!/usr/bin/env python3
"""
Route 1: Principled Figure-Type Routed Ensemble (Real+Context + 2-Stage SynthV3-5000).

Combines official panel predictions (`predictions_official.jsonl`) from two checkpoints
using a priori routing based on chart-type coverage in SynthV3-5000:
  - `absent_guard` (Rule A, 100% a priori): uses 2-Stage on chart types covered by SynthV3-5000,
    and falls back to Real+Context on chart/diagram types absent from SynthV3-5000
    (molecular structure diagram, scatter plot, multiple scatter plot, image panel, etc.).

Evaluates the merged predictions through the official `analyze_errors.py` pipeline.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Set

SYNTH_ABSENT_TYPES: Set[str] = {
    "molecular structure diagram",
    "image panel",
    "conceptual diagram",
    "reaction scheme",
    "process timing diagram",
    "scatter plot",
    "multiple scatter plot",
    "unknown",
    "",
}


def load_panel_types(metadata_path: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = str(rec.get("sample_id") or rec.get("id") or "")
            cls_map: Dict[str, str] = {}
            for c in rec.get("classification") or []:
                if isinstance(c, dict) and c.get("panel_id") is not None:
                    cls_map[str(c["panel_id"])] = str(c.get("label") or "").strip().lower()
            out[sid] = cls_map
    return out


def route_predictions(
    base_pred_path: Path,
    stage2_pred_path: Path,
    metadata_path: Path,
    out_pred_path: Path,
) -> dict:
    panel_types = load_panel_types(metadata_path)

    with base_pred_path.open("r", encoding="utf-8") as f:
        base_rows = {json.loads(l)["sample_id"]: json.loads(l) for l in f if l.strip()}
    with stage2_pred_path.open("r", encoding="utf-8") as f:
        stg2_rows = {json.loads(l)["sample_id"]: json.loads(l) for l in f if l.strip()}

    merged_rows = []
    n_base, n_stg2 = 0, 0
    for sid, b_rec in base_rows.items():
        s_rec = stg2_rows.get(sid, {"data_extraction": {}})
        b_raw = b_rec.get("data_extraction") or {}
        s_raw = s_rec.get("data_extraction") or {}
        b_map = {str(k): v for k, v in b_raw.items()} if isinstance(b_raw, dict) else {str(p["panel_id"]): p.get("data", "") for p in b_raw}
        s_map = {str(k): v for k, v in s_raw.items()} if isinstance(s_raw, dict) else {str(p["panel_id"]): p.get("data", "") for p in s_raw}
        all_pids = list(dict.fromkeys(list(b_map.keys()) + list(s_map.keys())))
        cls_map = panel_types.get(sid, {})

        out_panels: Dict[str, str] = {}
        for pid in all_pids:
            ft = cls_map.get(pid, "")
            use_stg2 = ft not in SYNTH_ABSENT_TYPES
            if use_stg2 and pid in s_map:
                out_panels[pid] = s_map[pid]
                n_stg2 += 1
            elif pid in b_map:
                out_panels[pid] = b_map[pid]
                n_base += 1
            elif pid in s_map:
                out_panels[pid] = s_map[pid]
                n_stg2 += 1
        merged_rows.append({"sample_id": sid, "data_extraction": out_panels})

    out_pred_path.parent.mkdir(parents=True, exist_ok=True)
    with out_pred_path.open("w", encoding="utf-8") as f:
        for r in merged_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"samples": len(merged_rows), "panels_from_real": n_base, "panels_from_2stage": n_stg2}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate principled figure-type routed ensemble officially.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--metadata", default="data/raw/test_metadata.jsonl")
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--stage2-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    s = args.seed
    base_dir = Path(args.base_dir or f"data/resultados_pro_slide/lightonocr_3_4b_context_ce_seed{s}_hybrid")
    stg2_dir = Path(args.stage2_dir or f"data/resultados_pro_slide/lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed{s}_hybrid")
    out_dir = Path(args.out_dir or f"data/resultados_pro_slide/lightonocr_3_4b_routed_real_2stage_seed{s}_hybrid")

    out_pred = out_dir / "predictions_official.jsonl"
    stats = route_predictions(
        base_dir / "predictions_official.jsonl",
        stg2_dir / "predictions_official.jsonl",
        Path(args.metadata),
        out_pred,
    )
    print(f"[seed={s}] Routed predictions written to {out_pred}: {stats}")

    subprocess.run(
        [
            sys.executable,
            "analyze_errors.py",
            "--metadata",
            args.metadata,
            "--official-predictions",
            str(out_pred),
            "--out-dir",
            str(out_dir),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
