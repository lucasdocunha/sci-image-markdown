# Multiple Line Chart — Exemplo 01

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/3/fig_8`
- **Painel analisado (pior)**: `c` (de `4` painel(is) na figura)
- **Tipo (`figure_type`)**: `multiple line chart`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(9 linhas × 6 cols)` vs Pred `(5 linhas × 7 cols)` | Válida: `False`
- **Categorias de erro**: `tabela_invalida`
- **Artigo**: On the physical and chemical details of alumina atomic layer deposition: A combined experimental and numerical approach ©
- **Legenda**: FIG. 8. (Color online) Surface deposition rate of bulk  $\mathrm{Al}_2\mathrm{O}_3\langle \mathrm{s}\rangle$  at five different positions in TMA pulsing step for 100, 150, 200, and  $250^{\circ}\mathrm{C}$ , respectively. The bulk  $\mathrm{Al}_2\mathrm{O}_3$  growth rate is obtained from summation of the resulted bulk species  $\mathrm{O}\langle \mathrm{s}\rangle$  and  $\mathrm{Al}\langle \mathrm{s}\rangle$  in the two half reactions described in Eq. (17). Point A is located in the inlet area and point C in the outlet area.

## Imagem
![atomic-layer-deposition/simulation-usecase/3/fig_8](./01_atomic_layer_deposition_simulation_usecase_3_fig_8.jpg)

## Ground Truth Oficial — Painel `c`

| Flow Time (ms) | A ( kg/m^2s ) | B ( kg/m^2s ) | C ( kg/m^2s ) | D ( kg/m^2s ) | E ( kg/m^2s ) |
|---|---|---|---|---|---|
| 2.0 | 1.70e-4 | 0.00 | 0.00 | 0.00 | 0.80e-4 |
| 3.0 | 0.05e-4 | 0.00 | 0.00 | 0.00 | 1.25e-4 |
| 4.0 | 0.00 | 0.00 | 0.05e-4 | 0.00 | 0.40e-4 |
| 5.0 | 0.00 | 0.05e-4 | 0.35e-4 | 0.05e-4 | 0.05e-4 |
| 6.0 | 0.00 | 0.35e-4 | 0.75e-4 | 0.35e-4 | 0.00 |
| 7.0 | 0.00 | 0.70e-4 | 0.90e-4 | 0.70e-4 | 0.00 |
| 8.0 | 0.00 | 0.90e-4 | 0.50e-4 | 0.90e-4 | 0.00 |
| 9.0 | 0.00 | 0.60e-4 | 0.10e-4 | 0.60e-4 | 0.00 |
| 10.0 | 0.00 | 0.30e-4 | 0.00 | 0.30e-4 | 0.00 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `c`

| Flow Time (ms) | m (200°C) | o (200°C) | p (200°C) | A (200°C) | E (200°C) | C (200°C) |
|---|---|---|---|---|---|---|
| 2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 | 1.8e-10 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 10 | 0.0 | 0.0 |

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`multiple line chart` — Score `34.05` | RMS `0.00` | TEDS `68.11`)

| Flow Time (ms) | A ( kg/m^2s ) | B ( kg/m^2s ) | C ( kg/m^2s ) | D ( kg/m^2s ) | E ( kg/m^2s ) |
|---|---|---|---|---|---|
| 1.5 | 0.80e-4 | 0.00 | 0.00 | 0.00 | 0.10e-4 |
| 2.0 | 1.65e-4 | 0.00 | 0.00 | 0.00 | 0.40e-4 |
| 2.5 | 1.20e-4 | 0.00 | 0.00 | 0.00 | 0.70e-4 |
| 3.0 | 0.40e-4 | 0.00 | 0.00 | 0.00 | 0.95e-4 |
| 3.5 | 0.10e-4 | 0.00 | 0.00 | 0.00 | 1.00e-4 |
| 4.0 | 0.00 | 0.00 | 0.05e-4 | 0.00 | 0.80e-4 |
| 5.0 | 0.00 | 0.05e-4 | 0.30e-4 | 0.05e-4 | 0.50e-4 |
| 6.0 | 0.00 | 0.20e-4 | 0.60e-4 | 0.20e-4 | 0.20e-4 |
| 7.0 | 0.00 | 0.50e-4 | 0.80e-4 | 0.50e-4 | 0.05e-4 |
| 8.0 | 0.00 | 0.75e-4 | 0.70e-4 | 0.75e-4 | 0.00 |
| 9.0 | 0.00 | 0.75e-4 | 0.40e-4 | 0.75e-4 | 0.00 |
| 10.0 | 0.00 | 0.50e-4 | 0.15e-4 | 0.50e-4 | 0.00 |
| 12.0 | 0.00 | 0.10e-4 | 0.00 | 0.10e-4 | 0.00 |

### Painel `b` (`multiple line chart` — Score `40.26` | RMS `0.00` | TEDS `80.51`)

| Flow Time (ms) | A ( kg/m^2s ) | B ( kg/m^2s ) | C ( kg/m^2s ) | D ( kg/m^2s ) | E ( kg/m^2s ) |
|---|---|---|---|---|---|
| 2.0 | 1.68e-4 | 0.00 | 0.00 | 0.00 | 0.60e-4 |
| 3.0 | 0.10e-4 | 0.00 | 0.00 | 0.00 | 1.05e-4 |
| 4.0 | 0.00 | 0.00 | 0.05e-4 | 0.00 | 0.50e-4 |
| 5.0 | 0.00 | 0.05e-4 | 0.35e-4 | 0.05e-4 | 0.10e-4 |
| 6.0 | 0.00 | 0.30e-4 | 0.70e-4 | 0.30e-4 | 0.00 |
| 7.0 | 0.00 | 0.60e-4 | 0.90e-4 | 0.60e-4 | 0.00 |
| 8.0 | 0.00 | 0.85e-4 | 0.60e-4 | 0.85e-4 | 0.00 |
| 9.0 | 0.00 | 0.70e-4 | 0.20e-4 | 0.70e-4 | 0.00 |
| 10.0 | 0.00 | 0.40e-4 | 0.00 | 0.40e-4 | 0.00 |

### Painel `c` (`multiple line chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow Time (ms) | A ( kg/m^2s ) | B ( kg/m^2s ) | C ( kg/m^2s ) | D ( kg/m^2s ) | E ( kg/m^2s ) |
|---|---|---|---|---|---|
| 2.0 | 1.70e-4 | 0.00 | 0.00 | 0.00 | 0.80e-4 |
| 3.0 | 0.05e-4 | 0.00 | 0.00 | 0.00 | 1.25e-4 |
| 4.0 | 0.00 | 0.00 | 0.05e-4 | 0.00 | 0.40e-4 |
| 5.0 | 0.00 | 0.05e-4 | 0.35e-4 | 0.05e-4 | 0.05e-4 |
| 6.0 | 0.00 | 0.35e-4 | 0.75e-4 | 0.35e-4 | 0.00 |
| 7.0 | 0.00 | 0.70e-4 | 0.90e-4 | 0.70e-4 | 0.00 |
| 8.0 | 0.00 | 0.90e-4 | 0.50e-4 | 0.90e-4 | 0.00 |
| 9.0 | 0.00 | 0.60e-4 | 0.10e-4 | 0.60e-4 | 0.00 |
| 10.0 | 0.00 | 0.30e-4 | 0.00 | 0.30e-4 | 0.00 |

### Painel `d` (`multiple line chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow Time (ms) | A ( kg/m^2s ) | B ( kg/m^2s ) | C ( kg/m^2s ) | D ( kg/m^2s ) | E ( kg/m^2s ) |
|---|---|---|---|---|---|
| 2.0 | 1.72e-4 | 0.00 | 0.00 | 0.00 | 0.90e-4 |
| 2.5 | 0.40e-4 | 0.00 | 0.00 | 0.00 | 1.25e-4 |
| 3.0 | 0.05e-4 | 0.00 | 0.00 | 0.00 | 0.90e-4 |
| 4.0 | 0.00 | 0.00 | 0.05e-4 | 0.00 | 0.20e-4 |
| 5.0 | 0.00 | 0.10e-4 | 0.30e-4 | 0.10e-4 | 0.00 |
| 6.0 | 0.00 | 0.40e-4 | 0.80e-4 | 0.40e-4 | 0.00 |
| 7.0 | 0.00 | 0.80e-4 | 0.85e-4 | 0.80e-4 | 0.00 |
| 8.0 | 0.00 | 0.92e-4 | 0.40e-4 | 0.92e-4 | 0.00 |
| 9.0 | 0.00 | 0.50e-4 | 0.10e-4 | 0.50e-4 | 0.00 |
