# Multi-Axis Chart — Exemplo 01

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/20/fig_3`
- **Painel analisado (pior)**: `b` (de `2` painel(is) na figura)
- **Tipo (`figure_type`)**: `multi-axis chart`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(8 linhas × 7 cols)` vs Pred `(6 linhas × 7 cols)` | Válida: `False`
- **Categorias de erro**: `tabela_invalida`
- **Artigo**: Effects of gap size, temperature and pumping pressure on the fluid dynamics and chemical kinetics of in-line spatial atomic layer deposition of  $\mathrm{Al}_2\mathrm{O}_3$
- **Legenda**: Fig. 3. The effects of gap size on precursor intermixing with ideal pumping condition (0.22 torr) and  $200^{\circ}$ C deposition temperature: (a) TMA and water concentration in  $\mathrm{mol} / \mathrm{m}^3$  at water side (position B) with gap size 1, 1.5, and  $2 \mathrm{mm}$ , and (b) at TMA side (position C) with gap size 1, 1.5, and  $2 \mathrm{mm}$ .

## Imagem
![atomic-layer-deposition/simulation-usecase/20/fig_3](./01_atomic_layer_deposition_simulation_usecase_20_fig_3.jpg)

## Ground Truth Oficial — Painel `b`

| Time (s) | TMA-1mm (mol/m³) | TMA-1.5mm (mol/m³) | TMA-2mm (mol/m³) | Water-1mm (mol/m³) | Water-1.5mm (mol/m³) | Water-2mm (mol/m³) |
|---|---|---|---|---|---|---|
| 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.01 | 0.10E-3 | 0.80E-3 | 2.0E-3 | 0.00 | 0.50E-4 | 1.0E-4 |
| 0.02 | 0.20E-3 | 2.20E-3 | 3.8E-3 | 0.10E-4 | 1.20E-4 | 1.5E-4 |
| 0.03 | 0.30E-3 | 3.20E-3 | 3.9E-3 | 0.30E-4 | 1.80E-4 | 1.5E-4 |
| 0.04 | 0.50E-3 | 3.60E-3 | 4.0E-3 | 0.80E-4 | 2.00E-4 | 1.5E-4 |
| 0.06 | 1.00E-3 | 3.60E-3 | 4.0E-3 | 2.20E-4 | 2.00E-4 | 1.5E-4 |
| 0.08 | 1.60E-3 | 3.60E-3 | 4.0E-3 | 3.60E-4 | 2.00E-4 | 1.5E-4 |
| 0.10 | 2.10E-3 | 3.60E-3 | 4.0E-3 | 4.60E-4 | 2.00E-4 | 1.5E-4 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `b`

| Time (s) | TMA concentration (mol/m³) 1mm | TMA concentration (mol/m³) 1.5mm | TMA concentration (mol/m³) 2mm | Water concentration (mol/m³) 1mm | Water concentration (mol/m³) 1.5mm | Water concentration (mol/m³) 2mm |
|----------|--------------------------------|----------------------------------|--------------------------------|----------------------------------|------------------------------------|----------------------------------|
| 0.00     | 0.0                            | 0.0                              | 0.0                            | 0.0                              | 0.0                                 | 0.0                              |
| 0.02     | 2.0×10⁴                        | 3.0×10⁴                          | 4.0×10⁴                        | 1.0×10⁴                          | 2.0×10⁴                            | 3.0×10⁴                          |
| 0.04     | 2.0×10⁴                        | 3.0×10⁴                          | 4.0×10⁴                        | 1.0×10⁴                          | 2.0×10⁴                            | 3.0×10⁴                          |
| 0.06     | 2.0×10⁴                        | 3.0×10⁴                          | 4.0×10⁴                        | 1.0×10⁴                          | 2.0×10⁴                            | 3.0×10⁴                          |
| 0.08     | 2.0×10⁴                        | 3.0×10⁴                          | 4.0×10⁴                        | 1.0×10⁴                          | 2.0×10⁴                            | 3.0×10⁴                          |
| 0.10     | 2.0×10⁴                        | 3.0×10⁴                          | 4.0×10⁴                        | 1.0×10⁴                          | 2.0×10

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`multi-axis chart` — Score `34.77` | RMS `1.88` | TEDS `67.65`)

| Time (s) | TMA-1mm (mol/m³) | TMA-1.5mm (mol/m³) | TMA-2mm (mol/m³) | Water-1mm (mol/m³) | Water-1.5mm (mol/m³) | Water-2mm (mol/m³) |
|---|---|---|---|---|---|---|
| 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.01 | 0.00 | 0.10E-5 | 0.10E-5 | 0.10E-3 | 3.8E-3 | 5.5E-3 |
| 0.02 | 0.05E-5 | 0.50E-5 | 0.30E-5 | 0.20E-3 | 5.8E-3 | 6.5E-3 |
| 0.03 | 0.10E-5 | 0.80E-5 | 0.30E-5 | 1.0E-3 | 6.2E-3 | 6.6E-3 |
| 0.04 | 0.40E-5 | 0.90E-5 | 0.30E-5 | 3.5E-3 | 6.3E-3 | 6.6E-3 |
| 0.06 | 1.40E-5 | 0.90E-5 | 0.30E-5 | 4.9E-3 | 6.3E-3 | 6.6E-3 |
| 0.08 | 2.30E-5 | 0.90E-5 | 0.30E-5 | 5.4E-3 | 6.3E-3 | 6.6E-3 |
| 0.10 | 3.10E-5 | 0.90E-5 | 0.30E-5 | 5.8E-3 | 6.3E-3 | 6.6E-3 |

### Painel `b` (`multi-axis chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Time (s) | TMA-1mm (mol/m³) | TMA-1.5mm (mol/m³) | TMA-2mm (mol/m³) | Water-1mm (mol/m³) | Water-1.5mm (mol/m³) | Water-2mm (mol/m³) |
|---|---|---|---|---|---|---|
| 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.01 | 0.10E-3 | 0.80E-3 | 2.0E-3 | 0.00 | 0.50E-4 | 1.0E-4 |
| 0.02 | 0.20E-3 | 2.20E-3 | 3.8E-3 | 0.10E-4 | 1.20E-4 | 1.5E-4 |
| 0.03 | 0.30E-3 | 3.20E-3 | 3.9E-3 | 0.30E-4 | 1.80E-4 | 1.5E-4 |
| 0.04 | 0.50E-3 | 3.60E-3 | 4.0E-3 | 0.80E-4 | 2.00E-4 | 1.5E-4 |
| 0.06 | 1.00E-3 | 3.60E-3 | 4.0E-3 | 2.20E-4 | 2.00E-4 | 1.5E-4 |
| 0.08 | 1.60E-3 | 3.60E-3 | 4.0E-3 | 3.60E-4 | 2.00E-4 | 1.5E-4 |
| 0.10 | 2.10E-3 | 3.60E-3 | 4.0E-3 | 4.60E-4 | 2.00E-4 | 1.5E-4 |
