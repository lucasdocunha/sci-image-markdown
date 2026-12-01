# Piores Exemplos por Tipo de Gráfico — `LightOnOCR-3-4B + Context` (Score 40.20)

Seleção das **3 piores figuras distintas** (imagem original + Ground Truth oficial + predição do modelo) para cada um dos **10 tipos de gráfico com Score < 40** na validação oficial ICDAR 2026 Task 2 (`605` painéis / `373` figuras).

| # | Tipo de Gráfico | N (Val) | Score Médio | RMS Médio | TEDS Médio | Pasta |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 01 | **Stacked Spectra Chart** | 32 | 27.72 | 2.02 | 53.41 | [`01_stacked_spectra_chart/`](./01_stacked_spectra_chart/) |
| 02 | **Reaction Scheme** | 9 | 29.24 | 0.00 | 58.49 | [`02_reaction_scheme/`](./02_reaction_scheme/) |
| 03 | **Multi Spectra Chart** | 79 | 31.36 | 5.20 | 57.51 | [`03_multi_spectra_chart/`](./03_multi_spectra_chart/) |
| 04 | **Molecular Structure Diagram** | 38 | 32.04 | 20.18 | 43.91 | [`04_molecular_structure_diagram/`](./04_molecular_structure_diagram/) |
| 05 | **Spectra Chart** | 35 | 32.69 | 1.89 | 63.50 | [`05_spectra_chart/`](./05_spectra_chart/) |
| 06 | **Heatmap & Contour Heatmap** | 17 | 30.21 | 9.90 | 50.52 | [`06_heatmap_e_contour/`](./06_heatmap_e_contour/) |
| 07 | **Multi-Axis Chart** | 44 | 34.76 | 16.29 | 53.23 | [`07_multi_axis_chart/`](./07_multi_axis_chart/) |
| 08 | **Reaction Energy Profile Diagram** | 11 | 37.79 | 8.46 | 67.13 | [`08_reaction_energy_profile/`](./08_reaction_energy_profile/) |
| 09 | **Multiple Line Chart** | 122 | 38.30 | 11.29 | 65.32 | [`09_multiple_line_chart/`](./09_multiple_line_chart/) |
| 10 | **Unknown** | 9 | 20.64 | 11.63 | 29.64 | [`10_unknown/`](./10_unknown/) |
