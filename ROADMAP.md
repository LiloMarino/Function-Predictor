<!-- ARQUIVO GERADO POR scripts/roadmap.py (skill feature-roadmap) -- NÃO EDITAR À MÃO. -->

> ⚠️ **Este arquivo é gerado automaticamente — não edite manualmente.** Toda mudança (inserir/atualizar/concluir/descartar/remover um item, cadastrar ou atualizar uma necessidade/decisão/marco, o cabeçalho) passa por `scripts/roadmap.py` (ver `SKILL.md`); uma edição direta aqui é sobrescrita sem aviso na próxima regeneração.

# Roadmap do Function Predictor

> Kanban do projeto, segue a metodologia da skill `feature-roadmap`. Companion: [DECISIONS.md](DECISIONS.md) — lá está o "porquê" (necessidades `N#` e decisões `D#`); aqui fica só o "o quê construir, em que ordem e em que estado está".
>
> **Regra de sincronização:** os dois documentos usam os mesmos IDs (`N#`, `D#`) e devem sempre concordar sobre a decisão vigente de cada item.
>
> **Última mudança (2026-12-03):** F2 ganhou os candidatos: paralelo por lotes, cache da especiação ou o motor de F3.

## Glossário

> Descrição completa de cada `N#`/`D#` em `DECISIONS.md`; `F#` é espelho do kanban abaixo. "Condiciona" é derivado dos cards: as `F#` que citam aquele `N#`/`D#`.

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **N1** | — | Saber se a evolução de topologia redescobre a regra de uma sequência ⭐ | — | [F4](#f4), [F5](#f5), [F6](#f6), [F7](#f7), [F8](#f8), [F9](#f9) | — | — | — |
| **N2** | — | Rodar evolução de topologia com populações grandes em tempo razoável ⭐ | — | [F1](#f1), [F2](#f2), [F3](#f3), [F4](#f4) | — | — | — |
| **N3** | — | Saber se uma rede aproxima f(x) dentro e fora do intervalo de treino | — | [F11](#f11) | — | — | — |
| **N4** | — | Descobrir a fórmula exata que gerou a sequência | — | [F12](#f12) | — | — | — |
| **N5** | — | Acompanhar e entender cada treino | — | [F10](#f10) | — | — | — |
| **D1** | — | Motor de NEAT para populações grandes | — | [F3](#f3) | — | — | 🔍 |
| [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | M1 | — | — | — | 🔍 |
| [**F3**](#f3) | Spike | Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU | M1 | — | Médio | Bom | ⏳ |
| [**F4**](#f4) | Spike | EvoX: evoluir só os pesos de uma rede de forma fixa | — | — | — | — | 🔍 |
| [**F5**](#f5) | Spike | Afinar os pesos do vencedor por gradiente (NEAT acha a forma, o gradiente os pesos) | — | — | Médio | Bom | 💤 |
| [**F6**](#f6) | Spike | Sair do platô: mutação fina × radiação | — | — | Baixo | Bom | 💤 |
| [**F7**](#f7) | Spike | Treinar só com senoides | — | — | Baixo | Bom | 💤 |
| [**F8**](#f8) | Spike | Rede que corrige as diferenças finitas (residual) | — | — | Médio | Incerto | 💤 |
| [**F9**](#f9) | Spike | Confirmar resultados e calibração com várias sementes | — | — | Baixo | Bom | 💤 |
| [**F10**](#f10) | Feature | Parar o treino sozinho quando ele estagna | — | — | Baixo | Bom | 💤 |
| [**F11**](#f11) | Feature | Experimento aproximar f(x) | — | — | — | — | 🔍 |
| [**F12**](#f12) | Feature | Experimento descobrir a fórmula (regressão simbólica) | — | — | — | — | 🔍 |

<details>
<summary><strong>Concluído / decidido / descartado (1 item — clique pra expandir)</strong></summary>

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**F1**](#f1) | Performance | Avaliador vetorizado: todas as janelas de uma vez | M1 | — | — | — | ✅ |

</details>

---

## 🚦 Livre pra pegar

> Derivado do grafo de dependências: os itens que podem ser pegos agora, com toda dependência já ✅. A ordem segue o plano: primeiro os itens de cada versão (ou marco) na ordem dele, depois o resto pelo "Destrava", que é quantos itens em aberto esperam por aquele, direta ou indiretamente. 💤 (sem prioridade) e 🚫 não entram.

| ID | Tipo | Resumo | Marco | Destrava | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | M1 · 2º | 0 | — | — | 🔍 |
| [**F3**](#f3) | Spike | Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU | M1 · 3º | 0 | Médio | Bom | ⏳ |
| [**F4**](#f4) | Spike | EvoX: evoluir só os pesos de uma rede de forma fixa | — | 0 | — | — | 🔍 |
| [**F11**](#f11) | Feature | Experimento aproximar f(x) | — | 0 | — | — | 🔍 |
| [**F12**](#f12) | Feature | Experimento descobrir a fórmula (regressão simbólica) | — | 0 | — | — | 🔍 |

---

## 🧭 Marcos

### M1 — Evolução em massa

> **Objetivo:** Treinar NEAT com 1.000+ indivíduos em minutos e saber qual motor usar daqui para frente.
>
> **Serve:** N2
>
> **Progresso:** 1/3 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F1**](#f1) | Performance | Avaliador vetorizado: todas as janelas de uma vez | — | ✅ Concluído |
| 2 | [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | [F1](#f1) | 🔍 Em avaliação |
| 3 | [**F3**](#f3) | Spike | Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU | [F1](#f1) | ⏳ Pendente |

### Sem marco

> Os itens ⏳ e 🔍 que ainda não entraram em nenhum marco, do que mais destrava trabalho para o que menos ("Destrava" é quantos itens em aberto esperam por aquele). É daqui que sai o próximo marco; os 💤 ficam só no kanban.

| ID | Tipo | Resumo | Serve | Depende de | Destrava | Status |
| --- | --- | --- | --- | --- | --- | --- |
| [**F4**](#f4) | Spike | EvoX: evoluir só os pesos de uma rede de forma fixa | N1, N2 | — | 0 | 🔍 Em avaliação |
| [**F11**](#f11) | Feature | Experimento aproximar f(x) | N3 | — | 0 | 🔍 Em avaliação |
| [**F12**](#f12) | Feature | Experimento descobrir a fórmula (regressão simbólica) | N4 | — | 0 | 🔍 Em avaliação |

---

## ⏳ Pendente

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Esforço | Risco | Valor | Custo-benefício |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F3** | Spike | Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU | N2 | D1 | M1 | [F1](#f1) | Médio | Médio | Alto | Bom |

<a id="f3"></a>
**F3 — Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU.** A pergunta: qual motor roda NEAT com 1.000 a 10.000 indivíduos mais rápido neste problema, e a velocidade custa qualidade? Candidatos: o neat-python com o avaliador de F1 (CPU, Windows) e o TensorNEAT (JAX na GPU, dentro do WSL2, onde o repositório já está clonado). O problema é o mesmo do experimento "próximo valor": as mesmas 6.000 janelas de treino e as 2.400 de teste, exportadas para um arquivo `.npz` que os dois lados leem. O código do benchmark mora em `benchmarks/` neste repositório; o lado do TensorNEAT roda pelo WSL com um ambiente próprio.

Critério: tempo por geração e MSE de teste do melhor genoma depois de um número fixo de gerações, para populações de 1.000, 3.000 e 10.000, com 2 sementes cada. O resultado fecha D1.

---

## 🔍 Em avaliação

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Falta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **F2** | Performance | O próximo gargalo depois do avaliador vetorizado | N2 | — | M1 | [F1](#f1) | Perfilar com py-spy a parte fora da avaliação numa geração de 3.000 a 10.000 genomas e escolher entre otimizar o neat-python por dentro (cache de distâncias) ou ficar com o motor que F3 escolher. |
| **F4** | Spike | EvoX: evoluir só os pesos de uma rede de forma fixa | N1, N2 | — | — | — | Decidir se entra no benchmark F3 como terceira opção, mesmo sem ser NEAT (o EvoX evolui os pesos de uma topologia fixa, não a topologia). |
| **F11** | Feature | Experimento aproximar f(x) | N3 | — | — | — | Escopo: NEAT ou rede comum treinada por gradiente, quantas funções, e como mostrar o erro dentro e fora do intervalo de treino. |
| **F12** | Feature | Experimento descobrir a fórmula (regressão simbólica) | N4 | — | — | — | Escolher a ferramenta (PySR é a candidata) e o vocabulário de operações, e decidir se a entrada é a janela de valores ou os pares (x, y). |

<a id="f2"></a>
**F2 — O próximo gargalo depois do avaliador vetorizado.** Com o avaliador de F1, a geração de 3.000 genomas leva 1,17 s: 0,60 s de avaliação e 0,55 s do resto do neat-python (especiação, que compara genomas par a par em Python, e reprodução). Com 1.000: 0,18 s de avaliação e 0,13 s do resto. Acima de 3.000 o resto tende a dominar, porque a especiação cresce com população × espécies.

Candidatos: (a) avaliar em paralelo **por lotes**, um lote de genomas por processo em vez de um genoma por vez, com as janelas carregadas uma vez em cada processo; o `ParallelEvaluator` genoma a genoma ficou mais lento que o serial (população 1.000: 0,57 s contra 0,33 s) e, mesmo perfeito, só acelera a parte da avaliação; (b) otimizar a especiação do neat-python (cache das distâncias entre genomas); (c) ficar com o motor que F3 escolher.

<a id="f4"></a>
**F4 — EvoX: evoluir só os pesos de uma rede de forma fixa.** O EvoX é um framework de algoritmos evolutivos em GPU (PyTorch desde a versão 1.0, roda com CUDA no Windows), mas não implementa NEAT: ele evolui os pesos de uma rede com forma fixa, com algoritmos como CMA-ES e PSO. O NEAT da mesma família é o TensorNEAT. Como o gargalo achado no treino `main` é justamente afinar pesos, um CMA-ES sobre a soma ponderada da janela pode ir longe aqui. Falta decidir se ele entra no benchmark como comparação de velocidade e qualidade, sabendo que não descobre topologia.

<a id="f11"></a>
**F11 — Experimento aproximar f(x).** Uma rede por função, com entrada x e saída f(x), treinada num intervalo e testada dentro e fora dele. Ganha módulo e notebook próprios, no mesmo formato do "próximo valor" (comando de treino no terminal, notebook só carrega).

<a id="f12"></a>
**F12 — Experimento descobrir a fórmula.** Uma busca simbólica que devolve uma expressão para cada sequência e é comparada com a fórmula real e com as redes dos outros experimentos. Ganha módulo e notebook próprios.

---

## 💤 Sem prioridade

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Esforço | Risco | Valor | Custo-benefício |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F5** | Spike | Afinar os pesos do vencedor por gradiente (NEAT acha a forma, o gradiente os pesos) | N1 | — | — | — | Médio | Baixo | Alto | Bom |
| **F6** | Spike | Sair do platô: mutação fina × radiação | N1 | — | — | [F1](#f1) | Baixo | Baixo | Médio | Bom |
| **F7** | Spike | Treinar só com senoides | N1 | — | — | — | Baixo | Baixo | Médio | Bom |
| **F8** | Spike | Rede que corrige as diferenças finitas (residual) | N1 | — | — | — | Médio | Médio | Médio | Incerto |
| **F9** | Spike | Confirmar resultados e calibração com várias sementes | N1 | — | — | [F1](#f1) | Baixo | Baixo | Médio | Bom |
| **F10** | Feature | Parar o treino sozinho quando ele estagna | N5 | — | — | — | Baixo | Baixo | Médio | Bom |

<a id="f5"></a>
**F5 — Afinar os pesos do vencedor por gradiente.** A pergunta: quanto o erro cai se a topologia que o NEAT achou ganha pesos ajustados pela derivada do erro, em vez de sorteados? O vencedor do `main` é linear, e com os mesmos 4 conexões os mínimos quadrados dão MSE 0,0057 contra 0,0114. Plano: converter o genoma num grafo diferenciável (numpy para redes lineares, JAX ou PyTorch para redes com neurônios ocultos), otimizar pesos e bias nas janelas de treino e comparar no teste com o vencedor original e as linhas de base. Pode virar etapa do treino (afinar os melhores de cada geração).

<a id="f6"></a>
**F6 — Sair do platô: mutação fina × radiação.** O `main` não melhora desde a geração 153. Duas hipóteses opostas, testadas retomando cópias do mesmo estado com o cfg mudado (o cfg é relido a cada retomada): (a) **fina**, `weight_mutate_power` de 0,5 para 0,1 e `weight_max_value` de 30 para 150, para afinar pesos grandes e precisos; (b) **radiação**, população maior e taxas de mutação estrutural mais altas. Critério: MSE de teste depois de 200 gerações, comparado com o `main` continuado sem mudança.

<a id="f7"></a>
**F7 — Treinar só com senoides.** As diferenças finitas já acertam polinômios, exponencial e log; a rede só tem espaço para ganhar em seno e cosseno. Plano: `build_train_sequences` com `TRIGONOMETRIC`, treino em `--run trig`, e a tabela de teste da seção 2 do notebook restrita às senoides. Critério: MSE de teste das senoides contra o do `main` (0,027) e o das diferenças finitas (0,082).

<a id="f8"></a>
**F8 — Rede que corrige as diferenças finitas.** Em vez de prever o próximo valor, a rede prevê a correção a somar à previsão das diferenças finitas de grau 4. Nos polinômios a correção certa é zero, então a rede só precisa aprender algo nas senoides. Plano: alvo da janela vira `alvo − previsão das diferenças finitas` no `build_window_set`, o avaliador soma as duas, e o resto do pipeline fica igual. Critério: MSE de teste por família contra o `main`.

<a id="f9"></a>
**F9 — Confirmar resultados e calibração com várias sementes.** O `compatibility_threshold = 2,4` saiu de uma rodada só por valor (2,0 / 2,4 / 2,8), e o resultado do `main` é de uma semente só. Plano: 3 sementes por valor de threshold e 3 sementes do treino padrão, 200 gerações cada (viável depois de F1), reportando média e variação do MSE de teste e do número de espécies.

<a id="f10"></a>
**F10 — Parar o treino sozinho quando ele estagna.** O `train-next-value` passa a aceitar `--patience N`: o treino para, com o estado salvo, depois de N gerações sem o melhor genoma melhorar. Mora no `_StateSaver` do `trainer.py`, que já acompanha o melhor de todas as gerações. O `main` teria parado na geração 253 com `--patience 100`.

---

## ✅ Concluído

| ID | Tipo | Resumo | Serve | D# | Marco |
| --- | --- | --- | --- | --- | --- |
| **F1** | Performance | Avaliador vetorizado: todas as janelas de uma vez | N2 | — | M1 |

<a id="f1"></a>
**F1 — Avaliador vetorizado: todas as janelas de uma vez.** `network_predictions` (em `evaluator.py`) calcula cada neurônio sobre as 6.000 janelas de uma vez com numpy, na ordem de `node_evals` do neat-python e com as mesmas fórmulas de ativação (cortes e escalas iguais). O treino passou a avaliar no processo principal: com o avaliador novo, despachar genomas ao `ParallelEvaluator` custava mais que avaliá-los, e empacotar a config para os processos consumia números do contador de neurônios a cada genoma.

Medição (skill `performance-tuning`, código antigo num worktree, mediana de 30 gerações, 2 rodadas): por genoma, 12,2 ms → 0,10 ms (118×) nos 700 genomas do treino `main`; por geração, população 300: 0,87–1,05 s (6 núcleos) → 0,094 s (1 núcleo); 1.000: 3,6–4,2 s → 0,32–0,35 s; 3.000: 11,8 s → 1,17 s. Fitness: 693 de 700 genomas idênticos bit a bit, os outros 7 diferem em 1e-16. Pausar e continuar segue idêntico ao treino direto.

Limitação: com 3.000 genomas, metade da geração (0,55 s) já é especiação e reprodução do neat-python, fora do avaliador (F2).

---

## 🚫 Descartado

> Nenhum item neste status.
