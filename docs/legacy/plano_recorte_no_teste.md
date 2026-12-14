# Recorte por painel com mais gráficos — Plano

> Status de cada passo marcado no checkbox.

**Objetivo:** medir o recorte por painel em muito mais figuras do que as 104 do dev, e usar esse volume para descobrir em que tipo de painel o recorte ajuda, em qual atrapalha e por quê.

## De onde vêm os gráficos a mais

O conjunto de teste da competição já está baixado e tem gabarito (`data/raw/test_metadata.jsonl`).

| Conjunto | Figuras com gabarito | Painéis | Figuras de vários painéis | Artigos com figuras de vários painéis |
|---|:-:|:-:|:-:|:-:|
| Dev (usado até agora) | 104 | 167 | 38 | 10 |
| Teste | 373 | 605 | 134 | 46 |
| Treino | 723 | — | 344 | 99 |

- **Teste:** 3,5 vezes mais figuras e quase 5 vezes mais artigos. Nenhuma figura dele está no treino (conferido por id).
- **É a mesma régua da competição e a que o Lucas passou a usar na `main`** (373 figuras, 605 painéis). Lá o LightOnOCR com figura inteira tira 38,18. O 1º lugar tira 41,81, o 3º (Ricoh, que usa recorte) 38,67.
- **Treino fica de fora:** o modelo já viu essas figuras, então a nota sai inflada.

Com isso, o resultado do recorte deixa de depender de um artigo só (no dev, 17 dos 18 painéis recuperados eram do artigo `simulation-usecase/13`) e passa a ser comparável direto com a tabela da competição.

## O que esperamos descobrir

1. O ganho do híbrido (46,0 contra 42,1 no dev) se repete no teste, ou era efeito de um artigo?
2. Recortar tudo continua piorando a leitura dos números nos gráficos de verdade?
3. Em que situação o recorte atrapalha: painéis empilhados que dividem o eixo X, legenda que fica em outro painel, painel muito pequeno?
4. Em que situação o modelo pula ou embaralha painéis com a figura inteira: muitos painéis, painéis que não são gráfico, painéis muito parecidos?

## Passos

- [x] **1. Fila da noite**, com `scripts/fila_recorte_teste.sh` (resumo em `logs/fila_recorte_teste.log`). Rodou de 30/11 22:11 a 01/12 03:33, as rodadas fecharam sem erro com 373 figuras e 605 painéis cada. Nota oficial: figura inteira 36,98; recorte em tudo 39,79; figura inteira com nº de painéis no prompt 37,48. A base ficou 1,20 abaixo dos 38,18 do Lucas, diferença ainda não explicada. Três rodadas no teste, cada uma com saída em `outputs/analise_erros/<nome>`:

  | Rodada | Nome da saída | O que testa | Tempo estimado |
  |---|---|---|:-:|
  | Figura inteira | `teste_lightonocr_inteira` | Base. Deve ficar perto dos 38,18 do Lucas | ~1h |
  | Recorte em tudo | `teste_lightonocr_recorte` | Um painel por vez | ~1h30 |
  | Figura inteira + nº de painéis no prompt | `teste_lightonocr_inteira_paineis` | Se avisar quantos painéis há faz o modelo parar de pular painel, sem recortar | ~1h |

- [x] **2. Nota do híbrido.** Conta em cima das rodadas: figura inteira, e recorte só nos painéis que ficaram sem tabela. Feito em 01/12, saída em `outputs/analise_erros/teste_lightonocr_hibrido`. 47 dos 605 painéis estavam sem tabela na figura inteira e o recorte preencheu 46.

  | | Nota | Diferença para a figura inteira (IC95, bootstrap por figura) |
  |---|:-:|:-:|
  | Figura inteira | 36,98 | — |
  | Híbrido | 39,21 | +2,23 (de +1,25 a +3,35) |
  | Recorte em tudo | 39,79 | +2,81 (de +1,10 a +4,48) |
  | Figura inteira + nº de painéis no prompt | 37,48 | +0,50 (de −0,98 a +1,96) |

  O ganho do híbrido se repete no teste. Recorte em tudo contra híbrido dá +0,58 (de −0,70 a +1,83), sem diferença clara. Nos 558 painéis que já tinham tabela, o recorte não piora (40,09 → 40,72), ao contrário do dev.
- [ ] **3. Análise por grupo.** Nota de cada rodada separada por: tipo de painel, número de painéis da figura, posição dos painéis (lado a lado ou empilhados, calculado pelo bbox) e tamanho do painel. Lista dos painéis em que o recorte mais ganha e mais perde, com imagem.
  Feito em parte em 01/12, sobre a rodada `teste_lightonocr_recorte`. Falta a lista dos painéis em que o recorte mais ganha e mais perde, com imagem (só 4 painéis foram abertos).

  | Grupo | Painéis | Figura inteira | Recorte em tudo | Nota dos números (RMS) | Fatia da nota perdida |
  |---|:-:|:-:|:-:|:-:|:-:|
  | Espectros | 146 | 26,3 | 28,4 | 2,3 | 29% |
  | Várias linhas | 122 | 30,4 | 34,2 | 8,5 | 22% |
  | Não é gráfico e outros | 88 | 31,4 | 37,8 | 17,0 | 15% |
  | Vários conjuntos de pontos | 70 | 42,4 | 39,7 | 16,4 | 12% |
  | Dois eixos Y | 44 | 36,0 | 40,5 | 16,6 | 7% |
  | Pontos simples | 60 | 59,0 | 63,5 | 48,1 | 6% |
  | Linha simples | 47 | 57,9 | 58,7 | 39,2 | 5% |

  - **Espectros:** em 73% dos painéis o gabarito tem menos da metade das células numéricas (lista de picos, "peak at ∼257", traços). O modelo responde com a curva amostrada. Mesmo com gabarito numérico o RMS é 5,1.
  - **Várias linhas:** com 3 ou mais colunas no gabarito, de 51% a 58% dos painéis saem com colunas a menos (27,5 contra 42,6 quando o número de colunas bate). Quando bate, o modelo lista 84% dos pontos de X do gabarito, mas só 54% dos valores de Y ficam dentro de 10% (79% em linha simples).
  - **Posição e tamanho não explicam a nota.** Empilhado ganha +4,1 com o recorte, lado a lado +7,8, grade +3,9. O recorte perde em vários conjuntos de pontos (−2,7) e em barras (−2,4, só 11 painéis).
  - **Figuras de 5 ou mais painéis:** 50 painéis, nota 24,2, sem ganho do recorte; 28 são espectros.
  - **10 painéis sem bbox zeram no recorte em tudo.** Com a figura inteira neles a nota vai de 39,79 para 40,32 (conta sobre as duas rodadas).
  - **Ordem das colunas:** reordenar para a ordem do gabarito dá só +0,14 na nota geral.

- [ ] **4. Escolher o que testar em seguida** a partir do que a análise mostrar (seção abaixo). Esta etapa espera aprovação.

Preparação já feita (29/11): as duas rodadas novas foram testadas com 2 figuras cada e fecharam sem erro. A config nova é `configs/evaluation/lightonocr_resolucao_original_paineis.yaml`. O adapter do Lucas precisou ser baixado de novo, porque o cache do Hugging Face tinha sido apagado.

## Ideias candidatas para depois da análise

Nenhuma está decidida. A análise do passo 4 diz qual vale testar.

| Ideia | Que erro ataca | Custo |
|---|---|---|
| Híbrido como modo do script (hoje é só uma conta) | Painel pulado | Baixo, sem treino |
| Figura inteira com o painel destacado (os outros esmaecidos), em vez de recortar | Recorte que perde eixo e legenda; modelo que embaralha painéis | Médio, sem treino |
| Escolher por painel entre recorte e figura inteira (por tipo ou tamanho do painel) | Recorte que piora gráfico de verdade | Baixo, sem treino |
| Treinar o LightOnOCR com painéis recortados (o adapter atual só viu figura inteira) | Modelo que lê pior no recorte | Alto, treino no cluster |

## Decisões

- **O que vai para a equipe (01/12):** recorte em tudo, a maior nota (39,79). Híbrido e figura inteira entram como comparação.
- **Modelo:** LightOnOCR + adapter do Lucas, o mesmo do quarto e quinto testes. Resolução original.
- **Branch:** as rodadas dos passos 1 a 4 não mexem em código e ficam na `recorte-por-painel`. A `main` avançou bastante (TeleOCR, caption, avaliação oficial no teste); quando houver código novo, a branch nova sai da `main` atualizada.
- **10 painéis do teste não têm bbox.** No recorte em tudo eles ficam sem tabela. No híbrido ficam com a resposta da figura inteira.
- **Risco de usar o teste para escolher a técnica:** depois de várias rodadas olhando o teste, a nota dele deixa de ser uma medida limpa. O dev continua guardado como conferência final.
