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
| [**F14**](#f14) | Manutenção | Migrar o experimento "próximo valor" para o TensorNEAT | M1 | — | Médio | Bom | 💤 |

<details>
<summary><strong>Concluído / decidido / descartado (4 itens — clique pra expandir)</strong></summary>

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **D1** | — | Motor de NEAT para populações grandes | — | [F14](#f14) | — | — | ✅ |
| [**F11**](#f11) | Feature | Experimento aproximar f(x) | M3 | — | — | — | ✅ |
| [**F12**](#f12) | Feature | Busca simbólica (PySR) como método da grade | M3 | — | — | — | ✅ |
| [**F15**](#f15) | Feature | Grade problema × método: qualquer problema com qualquer método | M3 | — | — | — | ✅ |

</details>

---

## 🚦 Livre pra pegar

> Derivado do grafo de dependências: os itens que podem ser pegos agora, com toda dependência já ✅. A ordem segue o plano: primeiro os itens de cada versão (ou marco) na ordem dele, depois o resto pelo "Destrava", que é quantos itens em aberto esperam por aquele, direta ou indiretamente. 💤 (sem prioridade) e 🚫 não entram.

| ID | Tipo | Resumo | Marco | Destrava | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | M1 · 2º | 0 | — | — | 🔍 |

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
> **Progresso:** 3/3 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F15**](#f15) | Feature | Grade problema × método: qualquer problema com qualquer método | — | ✅ Concluído |
| 2 | [**F11**](#f11) | Feature | Experimento aproximar f(x) | — | ✅ Concluído |
| 3 | [**F12**](#f12) | Feature | Busca simbólica (PySR) como método da grade | — | ✅ Concluído |

---

## ⏳ Pendente

> Nenhum item neste status.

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

| ID | Tipo | Resumo | Serve | D# | Marco |
| --- | --- | --- | --- | --- | --- |
| **F11** | Feature | Experimento aproximar f(x) | N3 | — | M3 |
| **F12** | Feature | Busca simbólica (PySR) como método da grade | N4 | — | M3 |
| **F15** | Feature | Grade problema × método: qualquer problema com qualquer método | N1, N3, N4 | — | M3 |

<a id="f11"></a>
**F11 — Experimento aproximar f(x).** Segundo problema da grade: o modelo recebe x e prevê f(x), um treino por função, com qualquer método (`uv run train --problem fx --function <nome> --method neat|mlp --run <nome>`). As 8 funções do gerador têm uma instância fixa cada, com parâmetros sorteados por uma semente que depende só do nome da função; o treino usa 200 pontos com x de 0 a 40, "dentro" são os 199 pontos do meio entre os de treino e "fora" são 100 pontos de 40 a 60. x e y são normalizados pela média e pelo desvio do treino, e o MSE é medido em desvios-padrão do y de treino. A função fica gravada no treino: treino novo sem `--function`, retomada com outra função ou `--function` no próximo valor param com erro. O contrato do problema passou a dar conjuntos de teste nomeados ("teste" no próximo valor; "dentro" e "fora" no f(x)), e no f(x) cada ponto é o próprio grupo, então a validação da MLP sorteia 20% dos pontos. A régua é um polinômio de grau 4 por mínimos quadrados nos pontos de treino. O `notebooks/fx.ipynb` abre um treino: a função, a curva real contra a do modelo e a da régua com a faixa de treino sombreada, a tabela de MSE de treino, dentro e fora com o número de pontos, e as seções do método, que subiram para `neat_core` e `mlp_core` e servem aos dois notebooks.

Verificado em escala reduzida (cerca de 1 minuto no total): o `main` do próximo valor continua sem mudança e o notebook dele roda; treinos reduzidos do f(x) com NEAT (pausado e retomado), NEAT com Adam e MLP rodam, e o notebook roda nos três. Régua do polinômio, MSE dentro / fora: ~0 nos 4 polinômios, exponencial 1,0e-5 / 0,27, logaritmo 1,6e-3 / 8,9, seno 0,83 / 633, cosseno 0,85 / 103. Protocolo para o usuário no README: as 8 funções × NEAT puro, NEAT com 20 passos de Adam e MLP com poda, população 300, 400 gerações, semente 42. Critério, medido no treino que o usuário roda: MSE dentro e fora por função e método, contra a régua do polinômio.

<a id="f12"></a>
**F12 — Busca simbólica (PySR) como método da grade.** O experimento C virou o método `pysr` (`uv run train --problem <p> --method pysr --run <nome>`): o PySR recebe as entradas e os alvos de qualquer problema e devolve uma fórmula, com o vocabulário + − × ÷ potência sin cos exp log sqrt abs. Por padrão a busca roda num núcleo em modo determinístico (a mesma semente dá a mesma fórmula); `--parallel` usa todos os núcleos sem reprodutibilidade, e o modo fica gravado no treino. A busca anda em blocos de 10 iterações pelo `warm_start` e salva o estado depois de cada bloco: pausar e continuar dá a mesma busca que rodar direto. `--iterations` (padrão 100) diz quantas iterações rodam na sessão. O primeiro uso baixa e compila o Julia (uns 4 minutos). Cada função do gerador passou a ser uma expressão SymPy, a única definição dela: o numpy sai por `lambdify`, bit a bit igual ao código anterior, e cada instância sorteada tem a própria fórmula. "Achou a fórmula", para qualquer método no f(x): o modelo acerta a função real de x = 0 a 120 (três vezes o intervalo de treino, 2.401 pontos) com erro máximo abaixo de 0,01 desvio-padrão do y de treino. O notebook do f(x) mostra o veredito com o gráfico até 120 e, nos treinos de PySR, a fórmula real ao lado da achada (na escala real) e o hall da fama; o do próximo valor mostra a regra de recorrência achada.

Verificado em escala reduzida (uns 9 minutos, fora a instalação do Julia): os dados do gerador saem byte a byte iguais e o `main` continua sem mudança; no `quadratic`, 10 iterações acharam 0,1641·x² − 2,8103·x − 0,4458, a fórmula real (erro máximo 6e-12), e 5 + processo novo + 5 deram o mesmo hall da fama que 10 direto; no próximo valor, 10 iterações deram MSE de teste 0,0198, ao lado das diferenças finitas (0,0205); um NEAT reduzido dá "não achou"; os notebooks rodam em treinos de PySR e de NEAT. Protocolo para o usuário no README: as 8 funções do f(x) e o próximo valor, semente 42, modo determinístico. Critério, medido no treino que o usuário roda: em quantas das 8 funções o PySR achou a fórmula, e o MSE dentro e fora contra os outros métodos e a régua do polinômio.

<a id="f15"></a>
**F15 — Grade problema × método: qualquer problema treinado com qualquer método.** Um problema é um conjunto de dados com o próprio jeito de medir o erro (entradas, alvos e o grupo de cada linha); um método é um jeito de treinar um modelo nesses dados, e todo modelo responde por `predict`, que é por onde as réguas e o notebook comparam métodos. O comando `uv run train --problem <problema> --method <método> --run <nome>` substitui o `train-next-value`, com opções comuns (`--seed`, `--minutes`) e as de cada método (NEAT: `--generations`, `--patience`, `--tune-steps`, `--tune-mode`, `--set`; MLP: `--hidden` e `--prune`/`--no-prune`); opção de outro método, método diferente do gravado ou opção diferente da gravada param com erro. Os treinos ficam em `runs/<problema>/<nome>/`, e o `main` existente abre sem mudança como próximo valor com NEAT. O problema define as entradas e o NEAT recebe `num_inputs` por cima do `config/neat.cfg`, que segue único. Entraram dois métodos: o NEAT (com e sem a afinação por gradiente) e a MLP com poda, que saiu do benchmark e ganhou pausa e retomada, com o `benchmarks/dense_prune.py` usando o método. O notebook do próximo valor abre um treino de cada vez, com as seções gerais para qualquer método, evolução, espécies e DNA nos treinos de NEAT e a curva da poda nos de MLP.

Verificado em escala reduzida (uns 2 minutos no total): o NEAT pelo comando novo dá o mesmo histórico e a mesma população, bit a bit, que o código anterior, direto e pausado no meio; o `main` copiado e retomado por 2 gerações bate com a referência e o arquivo original não mudou; a MLP pausada três vezes dá o mesmo treino que a direta; a tabela de MSE do `main` contra as réguas bate até a precisão numérica; o notebook roda de ponta a ponta num treino de NEAT e num de MLP; e o `dense_prune.py` reduzido reproduz os campos e as réguas do JSON anterior. Critério, medido no treino que o usuário roda: o `dense_prune.py` completo reproduzindo o MSE de teste de 0,00004 a 0,00012 da rede podada.

---

## 🚫 Descartado

> Nenhum item neste status.
