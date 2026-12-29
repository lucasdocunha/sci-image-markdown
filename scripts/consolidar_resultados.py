#!/usr/bin/env python3
import json
import os
import subprocess
import pandas as pd
from pathlib import Path

BASE_DIR = Path("/home/lucas.ocunha/sci-image-markdown")
OUT_DIR = BASE_DIR / "data" / "resultados_pro_slide"

CHECKPOINTS = [
    {
        "id": "lightonocr_3_4b_routed_real_2stage_seed42_hybrid",
        "display_name": "LightOnOCR-3-4B + Routed (Real + 2-Stage A Priori, seed 42, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_routed_real_2stage_seed123_hybrid",
        "display_name": "LightOnOCR-3-4B + Routed (Real + 2-Stage A Priori, seed 123, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_routed_real_2stage_seed2026_hybrid",
        "display_name": "LightOnOCR-3-4B + Routed (Real + 2-Stage A Priori, seed 2026, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2a_replay_real_ce_seed42_crop",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 42, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2a_replay_real_ce_seed42_hybrid",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 42, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2a_replay_real_ce_seed42",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 42, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2a_replay_real_ce_seed123_crop",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 123, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2a_replay_real_ce_seed123_hybrid",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 123, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2a_replay_real_ce_seed123",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 123, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2a_replay_real_ce_seed2026_crop",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 2026, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2a_replay_real_ce_seed2026_hybrid",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 2026, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2a_replay_real_ce_seed2026",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 2026, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2b_short1500_real_ce_seed42_crop",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 42, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2b_short1500_real_ce_seed42_hybrid",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 42, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2b_short1500_real_ce_seed42",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 42, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2b_short1500_real_ce_seed123_crop",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 123, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2b_short1500_real_ce_seed123_hybrid",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 123, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2b_short1500_real_ce_seed123",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 123, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2b_short1500_real_ce_seed2026_crop",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 2026, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2b_short1500_real_ce_seed2026_hybrid",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 2026, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_v2b_short1500_real_ce_seed2026",
        "display_name": "LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 2026, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed42_crop",
        "display_name": "LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 42, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed42_hybrid",
        "display_name": "LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 42, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed42",
        "display_name": "LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 42, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed123_crop",
        "display_name": "LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 123, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed123_hybrid",
        "display_name": "LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 123, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed123",
        "display_name": "LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 123, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed2026_crop",
        "display_name": "LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 2026, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed2026_hybrid",
        "display_name": "LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 2026, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed2026",
        "display_name": "LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 2026, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_200_ce_seed42_crop",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-200 (seed 42, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_200_ce_seed42_hybrid",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-200 (seed 42, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_200_ce_seed42",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-200 (seed 42, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_200_ce_seed123_crop",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-200 (seed 123, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_200_ce_seed123_hybrid",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-200 (seed 123, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_200_ce_seed123",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-200 (seed 123, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_200_ce_seed2026_crop",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-200 (seed 2026, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_200_ce_seed2026_hybrid",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-200 (seed 2026, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_200_ce_seed2026",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-200 (seed 2026, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_500_ce_seed42_crop",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-500 (seed 42, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_500_ce_seed42_hybrid",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-500 (seed 42, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_500_ce_seed42",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-500 (seed 42, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_500_ce_seed123_crop",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-500 (seed 123, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_500_ce_seed123_hybrid",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-500 (seed 123, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_500_ce_seed123",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-500 (seed 123, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_500_ce_seed2026_crop",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-500 (seed 2026, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_500_ce_seed2026_hybrid",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-500 (seed 2026, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synthv3_500_ce_seed2026",
        "display_name": "LightOnOCR-3-4B + Context + SynthV3-500 (seed 2026, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_seed42_crop",
        "display_name": "LightOnOCR-3-4B + Context (seed 42, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_seed42_hybrid",
        "display_name": "LightOnOCR-3-4B + Context (seed 42, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_seed42",
        "display_name": "LightOnOCR-3-4B + Context (seed 42, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_seed123_crop",
        "display_name": "LightOnOCR-3-4B + Context (seed 123, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_seed123_hybrid",
        "display_name": "LightOnOCR-3-4B + Context (seed 123, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_seed123",
        "display_name": "LightOnOCR-3-4B + Context (seed 123, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_seed2026_crop",
        "display_name": "LightOnOCR-3-4B + Context (seed 2026, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_seed2026_hybrid",
        "display_name": "LightOnOCR-3-4B + Context (seed 2026, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_seed2026",
        "display_name": "LightOnOCR-3-4B + Context (seed 2026, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_hybrid_context_synth324_ce_seed42_crop",
        "display_name": "LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 42, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_hybrid_context_synth324_ce_seed42_hybrid",
        "display_name": "LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 42, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_hybrid_context_synth324_ce_seed42",
        "display_name": "LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 42, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_hybrid_context_synth324_ce_seed123_crop",
        "display_name": "LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 123, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_hybrid_context_synth324_ce_seed123_hybrid",
        "display_name": "LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 123, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_hybrid_context_synth324_ce_seed123",
        "display_name": "LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 123, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_hybrid_context_synth324_ce_seed2026_crop",
        "display_name": "LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 2026, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_hybrid_context_synth324_ce_seed2026_hybrid",
        "display_name": "LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 2026, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_hybrid_context_synth324_ce_seed2026",
        "display_name": "LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 2026, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synth270_ce_seed42_crop",
        "display_name": "LightOnOCR-3-4B + Context + Synth270 (seed 42, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synth270_ce_seed42_hybrid",
        "display_name": "LightOnOCR-3-4B + Context + Synth270 (seed 42, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synth270_ce_seed42",
        "display_name": "LightOnOCR-3-4B + Context + Synth270 (seed 42, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synth270_ce_seed123_crop",
        "display_name": "LightOnOCR-3-4B + Context + Synth270 (seed 123, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synth270_ce_seed123_hybrid",
        "display_name": "LightOnOCR-3-4B + Context + Synth270 (seed 123, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synth270_ce_seed123",
        "display_name": "LightOnOCR-3-4B + Context + Synth270 (seed 123, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synth270_ce_seed2026_crop",
        "display_name": "LightOnOCR-3-4B + Context + Synth270 (seed 2026, Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synth270_ce_seed2026_hybrid",
        "display_name": "LightOnOCR-3-4B + Context + Synth270 (seed 2026, Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_synth270_ce_seed2026",
        "display_name": "LightOnOCR-3-4B + Context + Synth270 (seed 2026, Whole)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_crop",
        "display_name": "LightOnOCR-3-4B + Context (Crop+Fallback)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce_hybrid",
        "display_name": "LightOnOCR-3-4B + Context (Hybrid)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_context_ce",
        "display_name": "LightOnOCR-3-4B + Context (Title+Type+Caption)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_caption_ce",
        "display_name": "LightOnOCR-3-4B + Caption (CE Loss)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_3_4b_caption_icdar",
        "display_name": "LightOnOCR-3-4B + Caption (ICDAR Loss v3)",
        "local_target": "-",
    },
    {
        "id": "lightonocr_52_32",
        "display_name": "LightOnOCR-3-4B (Recorde)",
        "local_target": "52,32",
    },
    {
        "id": "lightonocr_synth15",
        "display_name": "LightOnOCR-3-4B + Synth15",
        "local_target": "51,72",
    },
    {
        "id": "qwen7b",
        "display_name": "Qwen2.5-VL-7B-Instruct",
        "local_target": "52,11",
    },
    {
        "id": "qwen3_vl_8b",
        "display_name": "Qwen3-VL-8B-Instruct",
        "local_target": "48,72",
    },
    {
        "id": "qwen3b",
        "display_name": "Qwen2.5-VL-3B-Instruct (Orig Res)",
        "local_target": "49,49",
    },
    {
        "id": "teleocr_lora_ce",
        "display_name": "TeleOCR + LoRA (CE loss)",
        "local_target": "-",
    },
    {
        "id": "teleocr_zero_shot",
        "display_name": "TeleOCR (Zero-Shot)",
        "local_target": "-",
    },
]

def main():
    rows = []
    for cp in CHECKPOINTS:
        cid = cp["id"]
        cp_dir = OUT_DIR / cid
        summary_file = cp_dir / "summary.json"
        local_report_file = cp_dir / "test_report_local.json"

        local_icdar = None
        local_rms = None
        local_teds = None
        if local_report_file.exists():
            with open(local_report_file) as f:
                rep = json.load(f)
                local_icdar = rep.get("icdar_score")
                local_rms = rep.get("icdar_rms")
                local_teds = rep.get("teds")

        if summary_file.exists():
            with open(summary_file) as f:
                s = json.load(f)
            
            weighted = s.get("weighted", 0.0)
            rms = s.get("rms", 0.0)
            teds = s.get("teds", 0.0)
            n_panels = s.get("n_panels", 0)
            extra_tables = s.get("extra_tables", 0)
            
            rows.append({
                "Checkpoint": cp["display_name"],
                "ID": cid,
                "Local (antigo)": cp["local_target"],
                "Local (re-executado)": f"{local_icdar*100:.2f}" if local_icdar is not None else "-",
                "Oficial (weighted)": f"{weighted:.2f}",
                "RMS oficial": f"{rms:.2f}",
                "TEDS oficial": f"{teds:.2f}",
                "n_panels": n_panels,
                "extra_tables": extra_tables,
                "Status": "Concluído"
            })
        else:
            rows.append({
                "Checkpoint": cp["display_name"],
                "ID": cid,
                "Local (antigo)": cp["local_target"],
                "Local (re-executado)": f"{local_icdar*100:.2f}" if local_icdar is not None else "-",
                "Oficial (weighted)": "-",
                "RMS oficial": "-",
                "TEDS oficial": "-",
                "n_panels": "-",
                "extra_tables": "-",
                "Status": "Pendente"
            })

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "tabela_resultados_slides.csv"
    df.to_csv(csv_path, index=False)
    print(f"Salvo CSV em {csv_path}")

    # Gera Markdown para apresentações/slides
    md_lines = [
        "# Resultados da Avaliação Oficial (Task 2 - Sci-ImageMiner)",
        "",
        "Avaliação realizada no split de **teste oficial (373 figuras, 605 painéis)** utilizando a métrica oficial por painel (DePlot Datapoints F1 para RMS e PubTables-1M para TEDS).",
        "",
        "### Referências da Competição no Teste (Top 3 & Baseline Oficial):",
        "",
        "| Referência | Abordagem | Oficial (`weighted`) | RMS Oficial | TEDS Oficial |",
        "| :--- | :--- | :---: | :---: | :---: |",
        "| 🥇 **1º Lugar: TeleOCR-VL** | Ensemble Multi-VLM + Sintéticos Massivos | **41.81** | 17.23 | 66.39 |",
        "| 🥈 **2º Lugar: VLMinators** | Qwen2.5-VL-7B + Contexto do Artigo | **40.80** | 17.29 | 64.31 |",
        "| 🥉 **3º Lugar: Ricoh_SRCB** | Multi-VLM + Recorte por Painel (Crop) | **38.67** | 16.23 | 61.12 |",
        "| 📌 **Baseline Oficial ICDAR** | Qwen3-VL-8B Zero-Shot | **35.97** | 14.08 | 57.86 |",
        "",
        "### Nossos Checkpoints (Tabela Comparativa):",
        "",
        "| Checkpoint | Métrica Local (antigo) | Oficial (`weighted`) | RMS Oficial | TEDS Oficial | Painéis Avaliados | Tabelas Extras | Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, r in df.iterrows():
        md_lines.append(
            f"| {r['Checkpoint']} | {r['Local (antigo)']} | {r['Oficial (weighted)']} | {r['RMS oficial']} | {r['TEDS oficial']} | {r['n_panels']} | {r['extra_tables']} | {r['Status']} |"
        )

    md_lines.extend([
        "",
        "### Modos de Inferência Avaliados (`Whole`, `Hybrid`, `Crop+Fallback`)",
        "",
        "Os checkpoints marcados com `(Whole)`, `(Hybrid)` e `(Crop+Fallback)` usam o **mesmo modelo treinado**, alterando apenas a estratégia de inferência multi-painel (`evaluate.py` + `evaluate_panels.py` + `src/inference/panels.py`):",
        "",
        "- **`Whole` (Figura Inteira):** envia a figura completa de uma só vez ao modelo. Em figuras com muitos painéis `(a), (b), (c)...`, o modelo ocasionalmente pula painéis (no `LightOnOCR-3-4B + Context`, 32 de 605 painéis ficaram sem tabela e receberam nota `0`, resultando em `40,20`).",
        "- **`Crop+Fallback` (Recorte em Tudo + Fallback):** recorta **todos** os painéis da figura pelo `bbox` do metadata e prediz cada painel isoladamente com o contexto do artigo, juntando depois as tabelas por `panel_id`. No split de teste existem **10 painéis** (em 6 figuras) cujo `bbox` está ausente ou com `panel_id` trocado no metadata (no recorte puro eles zerariam); o **fallback** reaproveita automaticamente a predição da figura inteira (`Whole`) para esses painéis sem `bbox` ou para qualquer recorte sem tabela válida (`40,20 → 41,83`).",
        "- **`Hybrid` (Figura Inteira + Recorte apenas nos Painéis Vazios — melhor resultado: `42,59`, média 3 seeds: `42,36 ± 0,34`):** mantém todas as tabelas já extraídas na inferência de figura inteira (preservando eixos X compartilhados e legendas entre painéis) e executa o recorte por `bbox` **somente nos painéis que ficaram vazios** (~3–6 min de inferência vs ~1h30 do recorte completo). Une o ganho de cobertura do recorte sem perder a precisão numérica da figura inteira (pico **`42,59`**, `RMS 18,88`, `TEDS 66,30` na `seed 123` — **+0,78 acima do 1º lugar do leaderboard `41,81`**).",
        "",
        "### Principais Achados Experimentais",
        "",
        "1. **Injeção de Contexto Completo (`Title + Domain + Figure Type + Caption`)** elevou a figura inteira de `38,18` → `40,20` (+2,02; média 3 seeds: `40,04 ± 0,25`).",
        "2. **Recorte Híbrido + Contexto (validação em 3 seeds: `42`, `123`, `2026`):** atingiu **`41,97`**, **`42,59`** (novo recorde) e **`42,51`**, com média **`42,36 ± 0,34`** (**+0,55 acima do 1º lugar `41,81`**, com todas as 3 seeds acima do 1º lugar e `+1,51` de vantagem média em RMS: `18,74` vs `17,23`). Até a média do `Crop+Fallback` (`41,93 ± 0,36`) superou o 1º lugar.",
        "3. **Experimento com 270 sintéticas adicionais (`Synth270`, 3 seeds):** sem contexto nas imagens sintéticas (e todas single-panel), a nota de figura inteira caiu levemente (`40,04 → 38,56 ± 0,33`), mas o recorte recuperou forte (`41,22 ± 0,52` no `Crop+Fallback`, pico `41,52`).",
        "4. **Experimento unificado com Treino Híbrido (843 recortes `bbox` + 324 sintéticas com contexto sintético alinhado, `HybridBBox + Context + Synth324`, 3 seeds):** atingiu `40,10 ± 0,57` no `Hybrid` (pico `40,67`, `RMS 17,96` na `seed 2026`). A análise de `eval_loss` mostrou overfitting após a época 1 (`0,372 → 0,395 → 0,421` em 3 épocas sobre 1.890 amostras) e diluição das figuras multi-painel no treino (`16,3%`), confirmando que aplicar o recorte híbrido **apenas na inferência** sobre o modelo treinado nos dados reais com contexto é a estratégia superior.",
        "",
        "---",
        "*Gerado automaticamente pelo pipeline de avaliação oficial.*",
    ])

    readme_path = OUT_DIR / "README.md"
    readme_path.write_text("\n".join(md_lines))
    print(f"Salvo README em {readme_path}")
    print("\n" + "\n".join(md_lines[:18]))

if __name__ == "__main__":
    main()
