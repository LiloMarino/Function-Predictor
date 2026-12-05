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
| **N1** | — | Saber se a evolução de topologia redescobre a regra de uma sequência ⭐ | — | [F14](#f14), [F15](#f15) | — | — | — |
| **N2** | — | Rodar evolução de topologia com populações grandes em tempo razoável ⭐ | — | [F2](#f2), [F14](#f14) | — | — | — |
| **N3** | — | Saber se uma rede aproxima f(x) dentro e fora do intervalo de treino | — | [F11](#f11), [F15](#f15) | — | — | — |
| **N4** | — | Descobrir a fórmula exata que gerou a sequência | — | [F12](#f12), [F15](#f15) | — | — | — |
| **N5** | — | Acompanhar e entender cada treino | — | — | — | — | — |
| [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | M1 | — | — | — | 🔍 |
| [**F11**](#f11) | Feature | Experimento aproximar f(x) | M3 | — | Médio | Bom | ⏳ |
| [**F12**](#f12) | Feature | Busca simbólica (PySR) como método da grade | M3 | — | Médio | Bom | ⏳ |
| [**F14**](#f14) | Manutenção | Migrar o experimento "próximo valor" para o TensorNEAT | M1 | — | Médio | Bom | 💤 |
| [**F15**](#f15) | Feature | Grade problema × método: qualquer problema com qualquer método | M3 | — | Alto | Bom | ⏳ |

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
| [**F15**](#f15) | Feature | Grade problema × método: qualquer problema com qualquer método | M3 · 1º | 2 | Alto | Bom | ⏳ |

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
> **Progresso:** 0/3 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F15**](#f15) | Feature | Grade problema × método: qualquer problema com qualquer método | — | ⏳ Pendente |
| 2 | [**F11**](#f11) | Feature | Experimento aproximar f(x) | [F15](#f15) | ⏳ Pendente |
| 3 | [**F12**](#f12) | Feature | Busca simbólica (PySR) como método da grade | [F15](#f15) | ⏳ Pendente |

---

## ⏳ Pendente

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Esforço | Risco | Valor | Custo-benefício |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F11** | Feature | Experimento aproximar f(x) | N3 | — | M3 | [F15](#f15) | Médio | Baixo | Alto | Bom |
| **F12** | Feature | Busca simbólica (PySR) como método da grade | N4 | — | M3 | [F15](#f15) | Médio | Médio | Alto | Bom |
| **F15** | Feature | Grade problema × método: qualquer problema com qualquer método | N1, N3, N4 | — | M3 | — | Alto | Médio | Alto | Bom |

<a id="f11"></a>
**F11 — Experimento aproximar f(x).** Um problema novo na grade do F15: entrada x, saída f(x), um treino por função (`--problem fx --function <nome>`), com qualquer método da grade. As 8 funções do projeto (reta, quadrática, cúbica, quártica, exponencial, log, seno, cosseno), uma instância de cada com parâmetros sorteados por semente fixa; treino em x de 0 a 40 com 200 pontos; avaliação "dentro" em pontos entre os de treino e "fora" em x de 40 a 60.

Plano: o problema gera os pontos e a normalização fixa pelo intervalo de treino, e o notebook `notebooks/fx.ipynb` abre um treino: a curva real contra a do modelo com a faixa de treino sombreada, o MSE dentro e fora, e a régua de um polinômio de grau 4 ajustado por mínimos quadrados nos mesmos pontos (exato nos polinômios, sem chance nas senoides fora do intervalo). As seções do método aparecem como no próximo valor. Protocolo para o usuário rodar, documentado com os comandos: as 8 funções com NEAT, NEAT com Adam e MLP com poda. Critério, medido no treino que o usuário roda: MSE dentro e fora por função e método, contra a régua do polinômio.

<a id="f12"></a>
**F12 — Busca simbólica (PySR) como método da grade.** O experimento C vira método: o PySR recebe as entradas e os alvos de qualquer problema e devolve uma expressão. No f(x) ela é a fórmula da função, comparável com a real; no próximo valor é uma regra de recorrência, comparável com as diferenças finitas. Vocabulário amplo, que não entrega a resposta: + − × ÷ potência sin cos exp log sqrt abs.

Plano: `--method pysr` no comando do F15, com as opções do PySR (iterações, `--minutes`), salvamento e retomada pelo `warm_start` do próprio PySR; o PySR baixa o Julia sozinho no primeiro uso. Cada função do gerador passa a dar a própria fórmula a partir dos parâmetros sorteados, e o notebook do f(x) mostra a fórmula real ao lado da achada, o MSE dentro e fora e se a forma bate (as mesmas operações, com constantes próximas). Protocolo para o usuário rodar, documentado com os comandos: as 8 funções do f(x) e o próximo valor. Critério, medido no treino que o usuário roda: em quantas das 8 funções a forma bate, e o MSE dentro e fora contra os outros métodos.

<a id="f15"></a>
**F15 — Grade problema × método: qualquer problema treinado com qualquer método.** Os experimentos A (próximo valor), B (aproximar f(x)) e C (descobrir a fórmula) e as ideias testadas até aqui (NEAT, NEAT com Adam, rede comum podada) se cruzam: um **problema** é um conjunto de dados com o próprio jeito de medir o erro, e um **método** é um jeito de treinar um modelo nesses dados. O usuário decidiu que C vira método (a busca simbólica do F12), que o comando é um só e que o notebook é um por problema, abrindo um treino de cada vez com as seções do método daquele treino.

Plano: um comando `uv run train --problem <problema> --method <método> --run <nome>`, no lugar do `train-next-value`, com opções comuns (`--seed`, `--minutes`) e as de cada método (NEAT: `--generations`, `--patience`, `--tune-steps`, `--tune-mode`, `--set`; MLP: camadas ocultas e poda); uma opção de outro método para com erro. Os treinos ficam em `runs/<problema>/<nome>/`, o método e as opções ficam gravados no treino, a retomada com opções diferentes para com erro, e o treino `main` que já existe continua abrindo como "próximo valor com NEAT", com a retomada idêntica de hoje. O problema define as entradas (a janela de 10 do próximo valor; o x do f(x)) e o NEAT recebe o número de entradas dele por cima do `config/neat.cfg`, que segue único. Entram dois métodos: o NEAT de hoje (com e sem a afinação do F5) e a MLP com poda do F13, que sai do benchmark e vira método, com pausa e retomada; o `benchmarks/dense_prune.py` passa a usar o método, com uma definição só. O problema "próximo valor" é o primeiro da grade, e o notebook dele mostra as seções gerais (dados, tabela contra as réguas, erro de um passo, extrapolação) para qualquer método e as do NEAT (evolução, espécies, DNA) só nos treinos de NEAT.

Verificação curta (10 minutos no total): o treino `main` abre sem mudança, o NEAT pelo comando novo dá o mesmo treino bit a bit que o `train-next-value` dava, a MLP retoma idêntica, e o notebook roda num treino de cada método. Critério, medido no treino que o usuário roda: as réguas do F13 (MSE de teste de 0,00004 a 0,00012 com a rede podada) reproduzidas pelo comando novo.

---

## 🔍 Em avaliação

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Falta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **F2** | Performance | O próximo gargalo depois do avaliador vetorizado | N2 | — | M1 | — | Decidir se a especiação do neat-python vale a otimização depois que o F3 escolheu o TensorNEAT: em população de 1.000 a 3.000 com teto de 50 nós o neat-python mediu mais rápido, então depende de se vamos treinar populações pequenas. Se não, descartar. |

<a id="f2"></a>
**F2 — O próximo gargalo depois do avaliador vetorizado.** Com o avaliador de F1, a geração de 3.000 genomas leva 1,17 s: 0,60 s de avaliação e 0,55 s do resto do neat-python (especiação, que compara genomas par a par em Python, e reprodução). Com 1.000: 0,18 s de avaliação e 0,13 s do resto. Acima de 3.000 o resto tende a dominar, porque a especiação cresce com população × espécies.

Candidatos: (a) avaliar em paralelo **por lotes**, um lote de genomas por processo em vez de um genoma por vez, com as janelas carregadas uma vez em cada processo; o `ParallelEvaluator` genoma a genoma ficou mais lento que o serial (população 1.000: 0,57 s contra 0,33 s) e, mesmo perfeito, só acelera a parte da avaliação; (b) otimizar a especiação do neat-python (cache das distâncias entre genomas); (c) ficar com o motor que F3 escolher.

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
