#!/usr/bin/env python3
"""
Validador rápido de datasets sintéticos no padrão da melhor versão
(LightOnOCR-3-4B + Context + Hybrid).

Uso:
    .venv/bin/python docs/guia_dados_sinteticos/validar_sintetico.py \
        --jsonl docs/guia_dados_sinteticos/exemplos_sinteticos/train_with_context.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import SciImageTableDataset

REQUIRED_CONTEXT_FIELDS = (
    "- Paper Title:",
    "- Domain:",
    "- Figure Type:",
    "- Figure Caption:",
)
FORBIDDEN_APPROX_RE = re.compile(r"(?:~|≈|\bapprox\.?\b)", re.IGNORECASE)


def count_markdown_tables(table_str: str) -> int:
    blocks = [b.strip() for b in table_str.strip().split("\n\n") if b.strip()]
    valid = 0
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip().startswith("|")]
        if len(lines) >= 3 and "---" in lines[1]:
            valid += 1
    return valid


def validate_jsonl(jsonl_path: str, max_table_chars: int = 2500) -> int:
    path = Path(jsonl_path).resolve()
    if not path.exists():
        print(f"[ERRO] Arquivo não encontrado: {path}")
        return 1

    base_dir = path.parent
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    fig_types: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    multi_count = 0
    total = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            total += 1
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"Linha {line_no}: JSON inválido ({exc})")
                continue

            cid = str(rec.get("id") or "").strip()
            if not cid:
                errors.append(f"Linha {line_no}: campo 'id' vazio")
            elif cid in seen_ids:
                errors.append(f"Linha {line_no}: id duplicado '{cid}'")
            seen_ids.add(cid)

            img_rel = str(rec.get("image") or "").strip()
            img_path = Path(img_rel) if os.path.isabs(img_rel) else (base_dir / img_rel)
            if not img_rel or not img_path.exists():
                errors.append(f"Linha {line_no} ({cid}): imagem não encontrada em '{img_path}'")
            else:
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except Exception as exc:
                    errors.append(f"Linha {line_no} ({cid}): imagem corrompida ({exc})")

            table = str(rec.get("table") or "").strip()
            if not table:
                errors.append(f"Linha {line_no} ({cid}): campo 'table' vazio")
            else:
                n_tables = count_markdown_tables(table)
                if n_tables == 0:
                    errors.append(f"Linha {line_no} ({cid}): nenhuma tabela Markdown válida (precisa de cabeçalho, separador '---' e >=1 linha)")
                if n_tables >= 2:
                    multi_count += 1
                if len(table) > max_table_chars:
                    warnings.append(f"Linha {line_no} ({cid}): tabela com {len(table)} chars (> {max_table_chars})")
                if FORBIDDEN_APPROX_RE.search(table):
                    warnings.append(f"Linha {line_no} ({cid}): contém símbolo de aproximação ('~', '≈' ou 'approx')")

            context = str(rec.get("context") or "").strip()
            if not context:
                errors.append(f"Linha {line_no} ({cid}): campo 'context' vazio (obrigatório na versão + Context)")
            else:
                missing = [field for field in REQUIRED_CONTEXT_FIELDS if field not in context]
                if missing:
                    errors.append(f"Linha {line_no} ({cid}): 'context' sem campos {missing}")

            fig_types[str(rec.get("figure_type") or "não informado").strip().lower()] += 1
            domains[str(rec.get("subdomain") or "não informado").strip()] += 1

    # Testa carregamento real pelo SciImageTableDataset
    if not errors and total > 0:
        try:
            ds = SciImageTableDataset(data_path=str(path), double_table_aug_prob=0.0)
            for i in range(len(ds)):
                sample = ds[i]
                assert sample["image"] is not None
                assert sample["context"], f"Contexto vazio no sample {i}"
                assert sample["table"], f"Tabela vazia no sample {i}"
        except Exception as exc:
            errors.append(f"Falha ao carregar com SciImageTableDataset: {exc}")

    print(f"=== Relatório de Validação: {path} ===")
    print(f"Total de amostras: {total}")
    if total > 0:
        pct_multi = 100.0 * multi_count / total
        print(f"Multi-painel (>=2 tabelas): {multi_count}/{total} ({pct_multi:.1f}%)  [ideal: ~40%-45%]")
        print("Distribuição de figure_type:")
        for k, v in fig_types.most_common():
            print(f"  - {k}: {v}")
        print("Distribuição de subdomain:")
        for k, v in domains.most_common():
            print(f"  - {k}: {v}")

    if warnings:
        print(f"\n[AVISOS: {len(warnings)}]")
        for w in warnings[:20]:
            print(f"  ! {w}")

    if errors:
        print(f"\n[ERROS: {len(errors)}]")
        for e in errors[:20]:
            print(f"  x {e}")
        return 1

    print("\n[OK] Dataset 100% válido e compatível com SciImageTableDataset (+ Context)!")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Valida dataset sintético no padrão LightOnOCR-3-4B + Context.")
    parser.add_argument("--jsonl", required=True, help="Caminho para train_with_context.jsonl")
    parser.add_argument("--max-table-chars", type=int, default=2500)
    args = parser.parse_args()
    raise SystemExit(validate_jsonl(args.jsonl, max_table_chars=args.max_table_chars))


if __name__ == "__main__":
    main()
