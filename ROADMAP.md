<!-- ARQUIVO GERADO POR scripts/roadmap.py (skill feature-roadmap) -- NÃO EDITAR À MÃO. -->

> ⚠️ **Este arquivo é gerado automaticamente — não edite manualmente.** Toda mudança (inserir/atualizar/concluir/descartar/remover um item, cadastrar ou atualizar uma necessidade/decisão/marco, o cabeçalho) passa por `scripts/roadmap.py` (ver `SKILL.md`); uma edição direta aqui é sobrescrita sem aviso na próxima regeneração.

# Roadmap do Function Predictor

> Kanban do projeto, segue a metodologia da skill `feature-roadmap`. Companion: [DECISIONS.md](DECISIONS.md) — lá está o "porquê" (necessidades `N#` e decisões `D#`); aqui fica só o "o quê construir, em que ordem e em que estado está".
>
> **Regra de sincronização:** os dois documentos usam os mesmos IDs (`N#`, `D#`) e devem sempre concordar sobre a decisão vigente de cada item.
>
> **Arquivo morto:** [DECISIONS_ARCHIVE.md](DECISIONS_ARCHIVE.md) — itens encerrados saem dos dois documentos pra lá, inteiros. Consulta por ID.
>
> **Última mudança (2026-12-05):** TensorNEAT fora do GitHub desde 2026-12-03: F14 sem prioridade, o neat-python segue como motor; F6 a F10 passam a pendentes; F13 concluída.

## Glossário

> Descrição completa de cada `N#`/`D#` em `DECISIONS.md`; `F#` é espelho do kanban abaixo. "Condiciona" é derivado dos cards: as `F#` que citam aquele `N#`/`D#`.

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **N1** | — | Saber se a evolução de topologia redescobre a regra de uma sequência ⭐ | — | [F6](#f6), [F7](#f7), [F8](#f8), [F9](#f9), [F14](#f14) | — | — | — |
| **N2** | — | Rodar evolução de topologia com populações grandes em tempo razoável ⭐ | — | [F2](#f2), [F14](#f14) | — | — | — |
| **N3** | — | Saber se uma rede aproxima f(x) dentro e fora do intervalo de treino | — | [F11](#f11) | — | — | — |
| **N4** | — | Descobrir a fórmula exata que gerou a sequência | — | [F12](#f12) | — | — | — |
| **N5** | — | Acompanhar e entender cada treino | — | — | — | — | — |
| [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | M1 | — | — | — | 🔍 |
| [**F6**](#f6) | Spike | Sair do platô: mutação fina × radiação | — | — | Baixo | Bom | ⏳ |
| [**F7**](#f7) | Spike | Treinar só com senoides | — | — | Baixo | Bom | ⏳ |
| [**F8**](#f8) | Spike | Rede que corrige as diferenças finitas (residual) | — | — | Médio | Incerto | ⏳ |
| [**F9**](#f9) | Spike | Confirmar resultados e calibração com várias sementes | — | — | Baixo | Bom | ⏳ |
| [**F11**](#f11) | Feature | Experimento aproximar f(x) | M3 | — | — | — | 🔍 |
| [**F12**](#f12) | Feature | Experimento descobrir a fórmula (regressão simbólica) | M3 | — | — | — | 🔍 |
| [**F14**](#f14) | Manutenção | Migrar o experimento "próximo valor" para o TensorNEAT | M1 | — | Médio | Bom | 💤 |

<details>
<summary><strong>Concluído / decidido / descartado (1 item — clique pra expandir)</strong></summary>

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **D1** | — | Motor de NEAT para populações grandes | — | [F14](#f14) | — | — | ✅ |

</details>

---

## 🚦 Livre pra pegar

> Derivado do grafo de dependências: os itens que podem ser pegos agora, com toda dependência já ✅. A ordem segue o plano: primeiro os itens de cada versão (ou marco) na ordem dele, depois o resto pelo "Destrava", que é quantos itens em aberto esperam por aquele, direta ou indiretamente. 💤 (sem prioridade) e 🚫 não entram.

| ID | Tipo | Resumo | Marco | Destrava | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | M1 · 2º | 0 | — | — | 🔍 |
| [**F11**](#f11) | Feature | Experimento aproximar f(x) | M3 · 1º | 0 | — | — | 🔍 |
| [**F12**](#f12) | Feature | Experimento descobrir a fórmula (regressão simbólica) | M3 · 2º | 0 | — | — | 🔍 |
| [**F6**](#f6) | Spike | Sair do platô: mutação fina × radiação | — | 0 | Baixo | Bom | ⏳ |
| [**F7**](#f7) | Spike | Treinar só com senoides | — | 0 | Baixo | Bom | ⏳ |
| [**F8**](#f8) | Spike | Rede que corrige as diferenças finitas (residual) | — | 0 | Médio | Incerto | ⏳ |
| [**F9**](#f9) | Spike | Confirmar resultados e calibração com várias sementes | — | 0 | Baixo | Bom | ⏳ |

---

## 🧭 Marcos

### M1 — Evolução em massa

> **Objetivo:** Treinar NEAT com 1.000+ indivíduos em minutos e saber qual motor usar daqui para frente.
>
> **Serve:** N2
>
> **Progresso:** 2/4 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | **F1** | Performance | Avaliador vetorizado: todas as janelas de uma vez | — | 📦 Arquivado |
| 2 | [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | — | 🔍 Em avaliação |
| 3 | **F3** | Spike | Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU | — | 📦 Arquivado |
| 4 | [**F14**](#f14) | Manutenção | Migrar o experimento "próximo valor" para o TensorNEAT | — | 💤 Sem prioridade |

### M3 — Os outros dois experimentos

> **Objetivo:** Aproximar f(x) e descobrir a fórmula, com o motor e o ajuste de pesos que os marcos anteriores escolherem.
>
> **Serve:** N3, N4
>
> **Progresso:** 0/2 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F11**](#f11) | Feature | Experimento aproximar f(x) | — | 🔍 Em avaliação |
| 2 | [**F12**](#f12) | Feature | Experimento descobrir a fórmula (regressão simbólica) | — | 🔍 Em avaliação |

### Sem marco

> Os itens ⏳ e 🔍 que ainda não entraram em nenhum marco, do que mais destrava trabalho para o que menos ("Destrava" é quantos itens em aberto esperam por aquele). É daqui que sai o próximo marco; os 💤 ficam só no kanban.

| ID | Tipo | Resumo | Serve | Depende de | Destrava | Status |
| --- | --- | --- | --- | --- | --- | --- |
| [**F6**](#f6) | Spike | Sair do platô: mutação fina × radiação | N1 | — | 0 | ⏳ Pendente |
| [**F7**](#f7) | Spike | Treinar só com senoides | N1 | — | 0 | ⏳ Pendente |
| [**F8**](#f8) | Spike | Rede que corrige as diferenças finitas (residual) | N1 | — | 0 | ⏳ Pendente |
| [**F9**](#f9) | Spike | Confirmar resultados e calibração com várias sementes | N1 | — | 0 | ⏳ Pendente |

---

## ⏳ Pendente

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Esforço | Risco | Valor | Custo-benefício |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F6** | Spike | Sair do platô: mutação fina × radiação | N1 | — | — | — | Baixo | Baixo | Médio | Bom |
| **F7** | Spike | Treinar só com senoides | N1 | — | — | — | Baixo | Baixo | Médio | Bom |
| **F8** | Spike | Rede que corrige as diferenças finitas (residual) | N1 | — | — | — | Médio | Médio | Médio | Incerto |
| **F9** | Spike | Confirmar resultados e calibração com várias sementes | N1 | — | — | — | Baixo | Baixo | Médio | Bom |

<a id="f6"></a>
**F6 — Sair do platô: mutação fina × radiação.** O `main` não melhora desde a geração 153. Duas hipóteses opostas, testadas retomando cópias do mesmo estado com o cfg mudado (o cfg é relido a cada retomada): (a) **fina**, `weight_mutate_power` de 0,5 para 0,1 e `weight_max_value` de 30 para 150, para afinar pesos grandes e precisos; (b) **radiação**, população maior e taxas de mutação estrutural mais altas. Critério, medido no treino que o usuário roda: MSE de teste depois de 200 gerações, comparado com o `main` continuado sem mudança.

<a id="f7"></a>
**F7 — Treinar só com senoides.** As diferenças finitas já acertam polinômios, exponencial e log; a rede só tem espaço para ganhar em seno e cosseno. Plano: `build_train_sequences` com `TRIGONOMETRIC`, treino em `--run trig`, e a tabela de teste da seção 2 do notebook restrita às senoides. Critério, medido no treino que o usuário roda: MSE de teste das senoides contra o do `main` (0,027) e o das diferenças finitas (0,082).

<a id="f8"></a>
**F8 — Rede que corrige as diferenças finitas.** Em vez de prever o próximo valor, a rede prevê a correção a somar à previsão das diferenças finitas de grau 4. Nos polinômios a correção certa é zero, então a rede só precisa aprender algo nas senoides. Plano: alvo da janela vira `alvo − previsão das diferenças finitas` no `build_window_set`, o avaliador soma as duas, e o resto do pipeline fica igual. Critério, medido no treino que o usuário roda: MSE de teste por família contra o `main`.

<a id="f9"></a>
**F9 — Confirmar resultados e calibração com várias sementes.** O `compatibility_threshold = 2,4` saiu de uma rodada só por valor (2,0 / 2,4 / 2,8), e o resultado do `main` é de uma semente só. Plano: o comando e o protocolo para o usuário rodar 3 sementes por valor de threshold e 3 sementes do treino padrão, 200 gerações cada (viável depois de F1), e a tabela com a média e a variação do MSE de teste e do número de espécies.

---

## 🔍 Em avaliação

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Falta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **F2** | Performance | O próximo gargalo depois do avaliador vetorizado | N2 | — | M1 | — | Decidir se a especiação do neat-python vale a otimização depois que o F3 escolheu o TensorNEAT: em população de 1.000 a 3.000 com teto de 50 nós o neat-python mediu mais rápido, então depende de se vamos treinar populações pequenas. Se não, descartar. |
| **F11** | Feature | Experimento aproximar f(x) | N3 | — | M3 | — | Escopo: NEAT ou rede comum treinada por gradiente, quantas funções, e como mostrar o erro dentro e fora do intervalo de treino. |
| **F12** | Feature | Experimento descobrir a fórmula (regressão simbólica) | N4 | — | M3 | — | Escolher a ferramenta (PySR é a candidata) e o vocabulário de operações, e decidir se a entrada é a janela de valores ou os pares (x, y). |

<a id="f2"></a>
**F2 — O próximo gargalo depois do avaliador vetorizado.** Com o avaliador de F1, a geração de 3.000 genomas leva 1,17 s: 0,60 s de avaliação e 0,55 s do resto do neat-python (especiação, que compara genomas par a par em Python, e reprodução). Com 1.000: 0,18 s de avaliação e 0,13 s do resto. Acima de 3.000 o resto tende a dominar, porque a especiação cresce com população × espécies.

Candidatos: (a) avaliar em paralelo **por lotes**, um lote de genomas por processo em vez de um genoma por vez, com as janelas carregadas uma vez em cada processo; o `ParallelEvaluator` genoma a genoma ficou mais lento que o serial (população 1.000: 0,57 s contra 0,33 s) e, mesmo perfeito, só acelera a parte da avaliação; (b) otimizar a especiação do neat-python (cache das distâncias entre genomas); (c) ficar com o motor que F3 escolher.

<a id="f11"></a>
**F11 — Experimento aproximar f(x).** Uma rede por função, com entrada x e saída f(x), treinada num intervalo e testada dentro e fora dele. Ganha módulo e notebook próprios, no mesmo formato do "próximo valor" (comando de treino no terminal, notebook só carrega).

<a id="f12"></a>
**F12 — Experimento descobrir a fórmula.** Uma busca simbólica que devolve uma expressão para cada sequência e é comparada com a fórmula real e com as redes dos outros experimentos. Ganha módulo e notebook próprios.

---

## 💤 Sem prioridade

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Esforço | Risco | Valor | Custo-benefício |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F14** | Manutenção | Migrar o experimento "próximo valor" para o TensorNEAT | N1, N2 | D1 | M1 | — | Médio | Médio | Alto | Bom |

<a id="f14"></a>
**F14 — Migrar o experimento "próximo valor" para o TensorNEAT.** O treino, o salvamento com retomada idêntica ao treino direto e o notebook de análise passam para o formato de genoma do TensorNEAT, rodando no WSL2. O treino `main` do neat-python (400 gerações, população 300) não é convertido: o experimento recomeça do zero no TensorNEAT, e o `main` antigo fica como referência de resultado (MSE 0,0114 no teste). O código do neat-python (treino, avaliador vetorizado, notebook) continua no repositório como régua de comparação, e o mesmo problema roda nos dois motores.

Plano: partir do `benchmarks/tensorneat_bench.py`, que já tem o problema e as ativações com os cortes do neat-python. O ambiente é um extra `tensorneat` do `pyproject.toml` (JAX com CUDA e o TensorNEAT fixado num commit), instalado pelo uv num venv Linux dentro do WSL. O TensorNEAT lê o mesmo `config/neat.cfg` do neat-python e traduz cada chave; as que não têm equivalente ficam listadas no código e na aula. O que não depende de motor (janelas, MSE por categoria, extrapolação, gráficos genéricos) sai do `neat_core/` para o pacote principal, e o lado TensorNEAT ganha o próprio pacote. Os tetos viram parâmetros do treino, gravados com ele: 50 nós (contando as 10 entradas), 100 conexões e espécies até metade da população, no máximo 400 (150 na população 300). O estado do algoritmo é salvo a cada geração com `State.save`, junto com o histórico (melhor genoma, MSE, espécies e tempo por geração), e a retomada precisa dar o mesmo resultado bit a bit que o treino direto. O notebook novo roda com o kernel do WSL, carrega um treino salvo e analisa o vencedor nas mesmas seções do atual. Critério, medido no treino que o usuário roda: o TensorNEAT, com a mesma configuração, chega a um MSE de teste da mesma ordem do `main` do neat-python (0,0114), com população 300 e 400 gerações, em 3 sementes; o resultado também se compara com a rede podada do F13 (MSE e conexões vivas).

---

## ✅ Concluído

> Nenhum item neste status.

---

## 🚫 Descartado

> Nenhum item neste status.
