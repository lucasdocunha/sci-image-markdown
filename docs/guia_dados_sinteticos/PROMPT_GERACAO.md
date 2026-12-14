# Prompt de Geração de Dados Sintéticos (com `context`)

Prompt padrão para gerar figuras sintéticas ALD/ALE já com `context` (título, domínio, tipo e legenda) no formato do `train_with_context.jsonl`.

A cada chamada, preencha os campos entre chaves:

| Campo | O que colocar |
| :--- | :--- |
| `{N}` | quantidade de amostras da chamada (recomendado: 3 a 5) |
| `{PANEL_SPEC}` | layout exato dos painéis (quantidade + tipo de cada painel) |
| `{DOMAIN}` | `Atomic Layer Deposition` ou `Atomic Layer Etching` |
| `{ID_START}` | primeiro número de usecase livre |
| `{EXEMPLOS}` | 2 a 4 linhas completas do `train_with_context.jsonl` (com `context`, sem `~` ou anotações nas células) |

As cotas por tipo e painéis estão na seção 2 do [README](./README.md). O gerador procedural [`scripts/generate_synthetic_v2.py`](../../scripts/generate_synthetic_v2.py) aplica as mesmas regras sem LLM.

---

## Prompt

```text
You are a synthetic data generator for scientific ALD/ALE (atomic layer deposition / atomic layer etching) figures, used to fine-tune a figure-to-table extraction model. The real examples at the end are a REFERENCE FOR FORMAT AND STYLE ONLY. Never copy their values, titles, headers, captions or IDs.

## This request (MANDATORY — follow exactly)
Generate EXACTLY {N} new samples. Every sample MUST have exactly this panel layout:

{PANEL_SPEC}

- Domain: {DOMAIN}   ("Atomic Layer Deposition" or "Atomic Layer Etching")
- IDs: start at {ID_START} and increment by 1, format
  synthetic__{domain_snake}__{experimental|simulation}_usecase__{number}__fig_{k}
  (domain_snake = "atomic_layer_deposition" or "atomic_layer_etching"; k = a plausible figure number)

## Layout rules
- The number of panels, their order and the chart type of each panel must match the layout above exactly. Do not add, merge, drop or reorder panels.
- If the layout has 1 panel: no (a)/(b) labels, a single Markdown table, and no "\n\n" inside "table".
- If the layout has 2–4 panels: label the panels (a), (b), ... in the figure and in the caption, and write one Markdown table per panel in the same order, separated by exactly one blank line ("\n\n"). The number of tables must equal the number of panels.
- The panels of one figure belong to the same study (same material/process) and show complementary measurements: do not repeat the same technique or the same plotted quantity in two panels of one figure.
- Across the {N} samples, vary the material, technique, conditions and visual style; only the layout stays fixed.

## Scientific realism
- Each sample is a figure from a plausible, distinct paper: a concrete material, precursor/co-reactant or etchant, substrate, technique and process conditions (e.g. TiN from TDMAT + N2 plasma on SiO2; HfO2 thermal ALE with HF + DMAC).
- Values must be physically plausible (realistic GPC/EPC, binding energies, 2θ positions, wavenumbers, reaction energies in eV or kJ/mol).
- Do not reuse the same material twice in one batch.

## Physical consistency (MANDATORY)
Every detail must match the material and the process stated in the title:
- Spectral bands/peaks belong to the stated material: XPS core levels of its elements, XRD reflections of its phase, FTIR/Raman modes of its bonds (no "Hf-O" band in a Ga2O3 film).
- Gas-phase species (QMS by-products) come from the stated precursor/co-reactant/etchant chemistry.
- Optical emission (OES), "PEALD" or "plasma ALE" only when the process uses a plasma; thermal processes never show plasma data.
- Plotted properties must make sense for the material: no resistivity for dielectrics such as HfO2, Al2O3 or SiO2; no band gap for metals.
- One unit system per quantity within a figure (do not mix eV and kJ/mol across panels).
- Experimental figures describe measurements; simulation figures (DFT, reactor models) describe computations. Never write "collected ex situ" or "measured" for simulated data, and the paper title must match (a DFT paper is not "reactor-scale modeling").

## Output per sample (in this order)
1. A self-contained Python matplotlib script that draws the figure and saves it to the "image" path (dpi 150, JPG). Build every plotted array FROM THE SAME VALUES that appear in the table, so the figure and the table match exactly. For continuous spectra you may draw smooth curves (e.g. sums of Gaussian/Lorentzian peaks), but the peak positions and heights must equal the table values. Vary the visual style: figure size (600×460 to 1100×520 px), fonts, legend position, grid on/off, colors, markers, line styles, log axes when natural, and panel labels placed inside or above each panel. Panel labels and legends must never overlap each other or the data.
2. One JSON line with EXACTLY these fields:
   "id", "image", "table", "context", "title", "figure_type", "subdomain", "caption"

## Field rules
- "image": "images/<id>.jpg"
- "table": Markdown table(s).
  * Headers include the units exactly as shown on the axis, e.g. "Binding Energy (eV)". For dual-axis plots, use "Quantity (unit)" for each series, optionally "Quantity (unit, left axis)"; never repeat words in a header.
  * Cells hold clean numbers only: never "~", "≈", "approx", and no annotations such as "(Peak)" or "(Valley)". Use a separate label column (e.g. "Peak Assignment") if peaks need names.
  * Continuous spectra (XPS, XRD, FTIR, Raman, PL): list the physical peaks and key extrema, never a uniform grid of points or rows of zeros.
  * No near-duplicate rows (e.g. two rows 0.1 s apart with the same values).
  * Total table length ≤ 2500 characters.
- "title": a realistic paper title (material + process + purpose), NOT a description of the axes. Every title in the batch must be different in wording, not only in the material name.
- "figure_type": the panel types in layout order, comma-separated, without repeating a type (e.g. "spectra chart, multiple line chart"; three stacked spectra panels → "stacked spectra chart").
- "subdomain": exactly {DOMAIN}.
- "caption": a realistic caption starting with a figure number in varied styles ("Fig. 3.", "FIG. 3.", "Figure 3."). For multi-panel figures, describe each panel with (a), (b), .... Say what is measured, on which material/sample, under which conditions, and which axis is which. It MUST NOT contain any numeric value that appears in the table. Qualitative trends are allowed ("saturates", "ALD window", "shift to higher binding energy"). Vary caption length (1–3 sentences) and wording; avoid templates like "Multiple line chart illustrating X versus Y". Do not repeat the same phrase (e.g. "within the ALD window") in several panels. Any closing remark ("dashed lines are fitted components", "error bars are standard deviations", "curves are offset for clarity") must describe something actually drawn in the figure.
- "context": exactly these 4 lines, joined by "\n":
  - Paper Title: <title>
  - Domain: <subdomain>
  - Figure Type: <figure_type>
  - Figure Caption: <caption>

## Self-check before answering
For each sample confirm:
1. number of tables = number of panels, and figure_type matches the layout;
2. no "~"/"≈"/"approx" in the table and no number from the table in the caption;
3. the script plots exactly the table values;
4. every peak, species, property and unit is consistent with the material, the process (thermal vs plasma) and the study type (experimental vs simulation);
5. title, caption and panels describe the same study, with no repeated phrases or techniques;
6. the JSON line is valid.

## Response format
For each sample: the Python script in a ```python block, then the JSON line in a ```json block (one line, valid JSON, newlines inside "table"/"context" escaped as \n). No other text.

## Reference examples (format only)
{EXEMPLOS}
```

---

## Exemplos de `{PANEL_SPEC}`

Painel único:
```text
1 panel:
(single) multi-axis chart — two Y axes (left and right) sharing one X axis
```

Multi-painel do mesmo tipo:
```text
3 panels:
(a) stacked spectra chart — XRD patterns with vertical offset
(b) stacked spectra chart — XRD patterns with vertical offset
(c) stacked spectra chart — XRD patterns with vertical offset
```

Multi-painel misto:
```text
2 panels:
(a) spectra chart — high-resolution XPS core level, reversed binding energy axis
(b) multiple line chart — 2–4 series vs a process parameter
```
