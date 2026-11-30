#!/usr/bin/env python3
"""
Gera os arquivos de dataset com Injeção de Contexto Completo do Artigo:
- Título do Artigo (source_title)
- Tipo da Figura / Gráfico (classification)
- Domínio Científico (subdomain)
- Legenda da Figura (caption)

Inspirado na abordagem da equipe VLMinators (2º lugar ICDAR 2026).
"""

import os
import json

def load_metadata():
    meta = {}
    meta_files = [
        "data/raw/train_metadata.jsonl",
        "data/raw/validation_metadata.jsonl",
        "data/raw/test_metadata.jsonl",
    ]
    for mf in meta_files:
        if os.path.exists(mf):
            with open(mf, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        cid = item.get("id")
                        if cid:
                            meta[cid] = item
    return meta

def build_context_string(item_meta):
    title = str(item_meta.get("source_title") or "").strip()
    caption = str(item_meta.get("caption") or "").strip()
    subdomain = str(item_meta.get("subdomain") or "").replace("_", " ").title().strip()
    
    classes = []
    for c in item_meta.get("classification") or []:
        if isinstance(c, dict) and "label" in c:
            classes.append(c["label"])
        elif isinstance(c, str):
            classes.append(c)
    unique_classes = list(dict.fromkeys(classes))
    fig_types = ", ".join(unique_classes).strip()

    parts = []
    if title:
        parts.append(f"- Paper Title: {title}")
    if subdomain:
        parts.append(f"- Domain: {subdomain}")
    if fig_types:
        parts.append(f"- Figure Type: {fig_types}")
    if caption:
        parts.append(f"- Figure Caption: {caption}")

    return "\n".join(parts), title, fig_types, subdomain, caption

def process_split(src_path, dst_path, meta_dict):
    if not os.path.exists(src_path):
        print(f"Arquivo não encontrado: {src_path}")
        return

    out_records = []
    with open(src_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            cid = rec.get("id")
            item_meta = meta_dict.get(cid, {})

            context_str, title, fig_types, subdomain, caption = build_context_string(item_meta)
            
            # Se a legenda não estiver no metadata, tenta o campo caption do próprio rec
            if not caption and rec.get("caption"):
                caption = str(rec["caption"]).strip()
                if context_str:
                    context_str += f"\n- Figure Caption: {caption}"
                else:
                    context_str = f"- Figure Caption: {caption}"

            rec["context"] = context_str
            rec["title"] = title
            rec["figure_type"] = fig_types
            rec["subdomain"] = subdomain
            rec["caption"] = caption
            out_records.append(rec)

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with open(dst_path, "w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Salvo {len(out_records)} registros em {dst_path}")

def main():
    print("=== Carregando metadados científicos ===")
    meta_dict = load_metadata()
    print(f"Metadados carregados para {len(meta_dict)} figuras.")

    splits = [
        ("data/processed/train.jsonl", "data/processed/train_with_context.jsonl"),
        ("data/processed/val.jsonl", "data/processed/val_with_context.jsonl"),
        ("data/processed/test.jsonl", "data/processed/test_with_context.jsonl"),
    ]

    for src, dst in splits:
        process_split(src, dst, meta_dict)

if __name__ == "__main__":
    main()
