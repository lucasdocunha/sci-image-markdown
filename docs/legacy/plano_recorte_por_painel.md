# Recorte por painel — Plano

> Status de cada passo marcado no checkbox.

**Objetivo:** medir, com a nota oficial no dev, se o 3B + adapter do Lucas (o modelo de 35,0) melhora quando cada painel da figura é enviado recortado, em vez da figura inteira.

**Regra do experimento:** mesmo modelo, mesmo prompt, mesma resolução e mesmo avaliador da rodada de 35,0 (`outputs/analise_erros/lora3b`). A única coisa que muda é o recorte. Sem treino, roda na RTX 3050.

## O que é

Muitas figuras têm vários gráficos juntos: (a), (b), (c)... Hoje a figura inteira vai para o modelo e ele precisa devolver todas as tabelas de uma vez. No recorte, a figura é cortada em pedaços, um por painel, e cada pedaço vai sozinho. O modelo devolve uma tabela por pedaço.

É como entregar uma pergunta por vez em vez da prova inteira: não tem como pular uma questão.

## O que já sabemos (medido em 23/11)

Nota oficial do modelo de 35,0 no dev, separada por tipo de figura:

| Tipo de figura | Figuras | Painéis | Nota | Painéis sem tabela |
|---|:-:|:-:|:-:|:-:|
| 1 painel | 68 | 68 | 38,1 | 2 |
| Vários painéis | 36 | 99 | 33,0 | 28 |

- Nas figuras de vários painéis, onde o modelo escreve a tabela a nota é 46,0. Os 28 painéis sem tabela levam zero.
- 27 desses 28 painéis são do artigo `atomic-layer-deposition/simulation-usecase/13` (figuras de 4 a 8 painéis). Ali o modelo não corta a resposta no meio: ele escreve uma tabela-resumo única, com uma linha por painel ("(a)", "(b)", "(c)"...), em vez de uma tabela para cada.
- A posição de cada painel já vem no metadata do dataset (campo `bbox`, com `panel_id`, `x`, `y`, `width`, `height`). No dev, os 167 painéis com gabarito têm bbox. No teste, 595 de 605.
- Nas 66 figuras com 1 bbox, o recorte é a figura inteira. A nota delas deve ficar igual, e isso serve de controle: se mudar, há erro no código.

**O que o recorte não resolve:** séries perdidas em gráficos de 1 painel, que é o nosso erro principal. Ali não há o que recortar.

## Branch

Branch nova `recorte-por-painel`, criada a partir de `analise-de-erros`.

- É na `analise-de-erros` que estão o avaliador oficial (`third_party/sci_imageminer_eval`), o `analyze_errors.py` e o código exato que gerou os 35,0.
- A `main` não tem o `analyze_errors.py`, e o `evaluate.py` dela salva só a primeira tabela por figura. Partir dela exigiria um merge antes (conflito provável no `evaluate.py`) e a comparação deixaria de ser limpa.

## Arquivos

Três arquivos novos. Nenhum arquivo existente é alterado.

| Arquivo | O que faz |
|---|---|
| `src/inference/panels.py` | `crop_panel(image, bbox)`: recorta o painel e não deixa o corte sair da imagem |
| `evaluate_panels.py` | Para cada figura do dev, recorta cada painel, pede a tabela ao modelo e grava no formato oficial (`sample_id` + `data_extraction` com `panel_id → tabela`) |
| `tests/test_panel_crop.py` | Testes do recorte: bbox normal, bbox que passa da borda |

Como cada recorte já sabe de qual painel é, some a etapa de casar tabela e painel pela ordem (`to_official_predictions` em `src/analysis/convert.py`). A nota sai com `analyze_errors.py --official-predictions`, opção que já existe.

## Passos

- [x] **1. Branch.** Desvio pedido pela Larissa: antes de criar a branch, merge da `main` na `analise-de-erros` (commit `dfa9b11`, sem conflito, 84 testes passando). `recorte-por-painel` saiu desse commit.
- [x] **2. Recorte com teste.** `tests/test_panel_crop.py` visto falhando (`ModuleNotFoundError: src.inference.panels`) e depois passando (4 testes). Além de `crop_panel`, o arquivo tem `predict_panels`, que roda o modelo em cada recorte e fica com a primeira tabela.
- [x] **3. Conferência visual.** Recortes de figuras de 2, 4, 6 e 8 painéis conferidos. O bbox não corta título nem legenda, mas apareceram dois riscos (seção "Achados da conferência visual").
- [x] **4. Script.** `evaluate_panels.py` rodado em 2 figuras de 1 painel: saída idêntica à da rodada de 35,0, então o código depois do merge reproduz o baseline. Tempo: cerca de 3,4 s por figura.
- [x] **5. Rodada completa.** 104 figuras do dev em cerca de 18 minutos, com `configs/evaluation/original_resolution.yaml` e o adapter 3B de `lucasoc/sci-image-models`. Log em `logs/eval_recorte.log`. Em 105 recortes o modelo devolveu mais de uma tabela e só a primeira foi usada.
- [x] **6. Nota oficial.** Saída em `outputs/analise_erros/lora3b_recorte`. Resultado na seção "Resultado (23/11)".

## Achados da conferência visual

- **Eixo X compartilhado.** Em painéis empilhados que dividem o mesmo eixo X (exemplo: `atomic-layer-deposition/experimental-usecase/17/fig_10`), os valores do eixo só aparecem no painel de baixo. O recorte do painel de cima fica sem eles, e o modelo não tem de onde ler o X.
- **Painéis que não são gráfico.** Dos 28 painéis sem tabela nas figuras de vários painéis, 22 são `molecular structure diagram` e 4 são `image panel`. O gabarito deles é uma tabela descritiva (exemplo: `| Functionalization | Surface Side | Notes |`), não dados lidos de um gráfico. O ganho do recorte nesses painéis depende de o modelo escrever uma tabela parecida com essa descrição.

Por causa disso, o resultado é reportado também por tipo de painel.

## Resultado (23/11)

Nota oficial no dev, 167 painéis. "Híbrido" = figura inteira, e recorte só nos painéis que ficaram sem tabela (28 painéis); calculado a partir das duas rodadas, sem rodar o modelo de novo.

| | Figura inteira | Recorte em tudo | Híbrido |
|---|:-:|:-:|:-:|
| Nota geral | 35,0 | 40,6 | 41,2 |
| RMS (números) | 15,6 | 14,8 | 15,6 |
| TEDS (formato) | 54,5 | 66,4 | 66,8 |
| Painéis sem tabela | 30 | 3 | 2 |
| Figuras de 1 painel (68 painéis) | 38,1 | 37,9 | 38,1 |
| Figuras de vários painéis (99 painéis) | 33,0 | 42,4 | 43,3 |
| Só o artigo `simulation-usecase/13` (42 painéis) | 15,3 | 40,5 | 38,6 |
| Sem o artigo `simulation-usecase/13` (125 painéis) | 41,7 | 40,6 | 42,1 |

Margem de erro da diferença para a figura inteira (IC95, bootstrap por figura): recorte em tudo +5,5 (de +0,6 a +10,3); híbrido +6,1 (de +2,2 a +10,1).

Painéis de figuras com vários painéis, por tipo:

| Tipo de painel | Painéis | Figura inteira | Recorte |
|---|:-:|:-:|:-:|
| molecular structure diagram | 27 | 4,5 | 35,6 |
| image panel | 7 | 10,8 | 37,2 |
| reaction scheme | 2 | 10,0 | 27,3 |
| line chart | 23 | 53,3 | 52,0 |
| multiple line chart | 21 | 45,1 | 37,5 |
| scatter plot | 8 | 64,1 | 67,6 |
| multiple scatter plot | 5 | 30,2 | 35,5 |
| Todos os gráficos de verdade | 63 | 48,4 | 46,4 |

Leitura:

- **O ganho vem todo dos painéis que não são gráfico** (diagramas, fotos, esquemas), concentrados em um artigo. Ali o modelo passou a escrever uma tabela por painel e ganhou nota de formato; a nota dos números continua zero.
- **Em gráfico de verdade o recorte não ajuda** (48,4 → 46,4; 19 painéis melhoram, 28 pioram). O pior caso é `multiple line chart` (45,1 → 37,5), coerente com o risco do eixo X compartilhado.
- **Sem o artigo `simulation-usecase/13`, o recorte em tudo não ganha nada** (41,7 → 40,6).
- **O híbrido fica com o ganho sem a perda**: não mexe em nenhum painel que já tinha tabela.
- **Controle:** nas figuras de 1 painel a nota ficou igual (38,1 → 37,9), mas só 30 das 68 tabelas saíram idênticas. O bbox de 1 painel nem sempre é a figura inteira, e um corte de poucos pixels já muda a resposta do modelo. Essa variação dá uma ideia do ruído de qualquer mudança pequena na imagem.

O que não foi medido: se o teste tem a mesma proporção de painéis que não são gráfico. No dev são 36 dos 99 painéis de figuras com vários painéis.

## Decisões

- **Prompt igual ao da rodada de 35,0**, mesmo ele pedindo uma tabela por painel. Se o modelo devolver mais de uma tabela num recorte, fica a primeira e o script conta quantas sobraram. Mudar o prompt seria um segundo experimento.
- **Sem ampliar o recorte.** Ele vai na resolução original. Ampliar para o modelo ler de perto fica para depois, se o recorte simples der sinal.
- **Só o dev.** Não gera submissão de teste nesta etapa (no teste, 10 painéis não têm bbox e precisam de tratamento à parte).
- **Todos os bbox da figura são recortados**, inclusive os de painéis sem gabarito (fotos, esquemas), porque no teste não se sabe quais painéis têm dados. Só os painéis com gabarito entram na nota.
