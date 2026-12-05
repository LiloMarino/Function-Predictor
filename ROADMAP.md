<!-- ARQUIVO GERADO POR scripts/roadmap.py (skill feature-roadmap) -- NÃO EDITAR À MÃO. -->

> ⚠️ **Este arquivo é gerado automaticamente — não edite manualmente.** Toda mudança (inserir/atualizar/concluir/descartar/remover um item, cadastrar ou atualizar uma necessidade/decisão/marco, o cabeçalho) passa por `scripts/roadmap.py` (ver `SKILL.md`); uma edição direta aqui é sobrescrita sem aviso na próxima regeneração.

# Roadmap do Function Predictor

> Kanban do projeto, segue a metodologia da skill `feature-roadmap`. Companion: [DECISIONS.md](DECISIONS.md) — lá está o "porquê" (necessidades `N#` e decisões `D#`); aqui fica só o "o quê construir, em que ordem e em que estado está".
>
> **Regra de sincronização:** os dois documentos usam os mesmos IDs (`N#`, `D#`) e devem sempre concordar sobre a decisão vigente de cada item.
>
> **Última mudança (2026-12-05):** TensorNEAT fora do GitHub desde 2026-12-03: F14 sem prioridade, o neat-python segue como motor; F6 a F10 passam a pendentes; F13 concluída.

## Glossário

> Descrição completa de cada `N#`/`D#` em `DECISIONS.md`; `F#` é espelho do kanban abaixo. "Condiciona" é derivado dos cards: as `F#` que citam aquele `N#`/`D#`.

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **N1** | — | Saber se a evolução de topologia redescobre a regra de uma sequência ⭐ | — | [F5](#f5), [F6](#f6), [F7](#f7), [F8](#f8), [F9](#f9), [F13](#f13), [F14](#f14) | — | — | — |
| **N2** | — | Rodar evolução de topologia com populações grandes em tempo razoável ⭐ | — | [F1](#f1), [F2](#f2), [F3](#f3), [F14](#f14) | — | — | — |
| **N3** | — | Saber se uma rede aproxima f(x) dentro e fora do intervalo de treino | — | [F11](#f11) | — | — | — |
| **N4** | — | Descobrir a fórmula exata que gerou a sequência | — | [F12](#f12) | — | — | — |
| **N5** | — | Acompanhar e entender cada treino | — | [F10](#f10) | — | — | — |
| [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | M1 | — | — | — | 🔍 |
| [**F5**](#f5) | Spike | Afinar por gradiente os pesos de cada genoma durante a evolução | M2 | — | Médio | Bom | ⏳ |
| [**F6**](#f6) | Spike | Sair do platô: mutação fina × radiação | — | — | Baixo | Bom | ⏳ |
| [**F7**](#f7) | Spike | Treinar só com senoides | — | — | Baixo | Bom | ⏳ |
| [**F8**](#f8) | Spike | Rede que corrige as diferenças finitas (residual) | — | — | Médio | Incerto | ⏳ |
| [**F9**](#f9) | Spike | Confirmar resultados e calibração com várias sementes | — | — | Baixo | Bom | ⏳ |
| [**F11**](#f11) | Feature | Experimento aproximar f(x) | M3 | — | — | — | 🔍 |
| [**F12**](#f12) | Feature | Experimento descobrir a fórmula (regressão simbólica) | M3 | — | — | — | 🔍 |
| [**F14**](#f14) | Manutenção | Migrar o experimento "próximo valor" para o TensorNEAT | M1 | — | Médio | Bom | 💤 |

<details>
<summary><strong>Concluído / decidido / descartado (6 itens — clique pra expandir)</strong></summary>

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **D1** | — | Motor de NEAT para populações grandes | — | [F3](#f3), [F5](#f5), [F14](#f14) | — | — | ✅ |
| [**F1**](#f1) | Performance | Avaliador vetorizado: todas as janelas de uma vez | M1 | — | — | — | ✅ |
| [**F3**](#f3) | Spike | Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU | M1 | — | — | — | ✅ |
| [**F4**](#f4) | Spike | EvoX: evoluir só os pesos de uma rede de forma fixa | — | — | — | — | 🚫 |
| [**F10**](#f10) | Feature | Parar o treino sozinho quando ele estagna | — | — | — | — | ✅ |
| [**F13**](#f13) | Spike | Rede grande por gradiente + poda, como régua para o NEAT | M2 | — | — | — | ✅ |

</details>

---

## 🚦 Livre pra pegar

> Derivado do grafo de dependências: os itens que podem ser pegos agora, com toda dependência já ✅. A ordem segue o plano: primeiro os itens de cada versão (ou marco) na ordem dele, depois o resto pelo "Destrava", que é quantos itens em aberto esperam por aquele, direta ou indiretamente. 💤 (sem prioridade) e 🚫 não entram.

| ID | Tipo | Resumo | Marco | Destrava | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | M1 · 2º | 0 | — | — | 🔍 |
| [**F5**](#f5) | Spike | Afinar por gradiente os pesos de cada genoma durante a evolução | M2 · 2º | 0 | Médio | Bom | ⏳ |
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
| 1 | [**F1**](#f1) | Performance | Avaliador vetorizado: todas as janelas de uma vez | — | ✅ Concluído |
| 2 | [**F2**](#f2) | Performance | O próximo gargalo depois do avaliador vetorizado | [F1](#f1) | 🔍 Em avaliação |
| 3 | [**F3**](#f3) | Spike | Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU | — | ✅ Concluído |
| 4 | [**F14**](#f14) | Manutenção | Migrar o experimento "próximo valor" para o TensorNEAT | [F3](#f3) | 💤 Sem prioridade |

### M2 — Pesos afinados por gradiente

> **Objetivo:** Saber quanto o ajuste de pesos por gradiente melhora o NEAT, medido contra uma rede grande treinada por gradiente e podada.
>
> **Serve:** N1
>
> **Progresso:** 1/2 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F13**](#f13) | Spike | Rede grande por gradiente + poda, como régua para o NEAT | — | ✅ Concluído |
| 2 | [**F5**](#f5) | Spike | Afinar por gradiente os pesos de cada genoma durante a evolução | [F3](#f3) | ⏳ Pendente |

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
| [**F6**](#f6) | Spike | Sair do platô: mutação fina × radiação | N1 | [F1](#f1) | 0 | ⏳ Pendente |
| [**F7**](#f7) | Spike | Treinar só com senoides | N1 | — | 0 | ⏳ Pendente |
| [**F8**](#f8) | Spike | Rede que corrige as diferenças finitas (residual) | N1 | — | 0 | ⏳ Pendente |
| [**F9**](#f9) | Spike | Confirmar resultados e calibração com várias sementes | N1 | [F1](#f1) | 0 | ⏳ Pendente |

---

## ⏳ Pendente

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Esforço | Risco | Valor | Custo-benefício |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F5** | Spike | Afinar por gradiente os pesos de cada genoma durante a evolução | N1 | D1 | M2 | [F3](#f3) | Médio | Baixo | Alto | Bom |
| **F6** | Spike | Sair do platô: mutação fina × radiação | N1 | — | — | [F1](#f1) | Baixo | Baixo | Médio | Bom |
| **F7** | Spike | Treinar só com senoides | N1 | — | — | — | Baixo | Baixo | Médio | Bom |
| **F8** | Spike | Rede que corrige as diferenças finitas (residual) | N1 | — | — | — | Médio | Médio | Médio | Incerto |
| **F9** | Spike | Confirmar resultados e calibração com várias sementes | N1 | — | — | [F1](#f1) | Baixo | Baixo | Médio | Bom |

<a id="f5"></a>
**F5 — Afinar por gradiente os pesos de cada genoma durante a evolução.** O usuário recusou afinar só o vencedor final: seria escolher a topologia antes de saber se outra, com os pesos também afinados, seria melhor, e usar o conhecimento de que uma rede linear resolve o problema. A versão que fica é geral: cada genoma avaliado ganha alguns passos de gradiente nos próprios pesos e bias antes de receber o fitness, e a busca de topologia continua comparando topologias já afinadas (evolução "lamarckiana" se os pesos afinados voltam ao genoma, "baldwiniana" se só o fitness muda).

Plano: roda sobre o neat-python, com o grafo de cada genoma em PyTorch na CPU (as mesmas ativações, com os cortes do neat-python) e N passos de Adam nas janelas de treino; medido em 20 passos, a geração de 300 genomas vai de 0,3 s para uns 5 s. O `train-next-value` ganha `--tune-steps N` (0 é o NEAT puro), `--tune-mode lamarckian|baldwinian`, `--set chave=valor` (repetível, sobrepõe uma chave do cfg sem mexer no arquivo) e `--minutes M` (para depois de M minutos de relógio); os quatro ficam gravados no treino, a retomada com valores diferentes para com erro, e pausar e continuar segue dando o mesmo treino bit a bit. Na lamarckiana, os pesos afinados voltam ao genoma dentro dos limites `weight_min_value`/`weight_max_value` do cfg e entram na distância de compatibilidade (termo de peso, coeficiente 0,5), então o número de espécies é acompanhado geração a geração para ver se o Adam fragmenta ou junta espécies.

Quatro braços, população 300 e 20 passos de Adam: NEAT puro, baldwiniana, lamarckiana e a divisão de trabalho proposta pelo usuário, com o NEAT só na estrutura e o Adam nos pesos (lamarckiana com radiação: `--set conn_add_prob=0.8 --set node_add_prob=0.5 --set activation_mutate_rate=0.3 --set weight_mutate_rate=0.2`). Protocolo para o usuário rodar, documentado com os comandos: 400 gerações por braço, mais o NEAT puro pelo mesmo tempo de relógio do braço mais lento, com 3 sementes (`--set seed=…`). Critério, medido no treino que o usuário roda: MSE de teste de cada braço contra o NEAT puro, o `main` (0,0114), as diferenças finitas (0,0205) e a rede podada do F13 (0,00004 a 0,00012), e o número de espécies por geração.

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
| **F2** | Performance | O próximo gargalo depois do avaliador vetorizado | N2 | — | M1 | [F1](#f1) | Decidir se a especiação do neat-python vale a otimização depois que o F3 escolheu o TensorNEAT: em população de 1.000 a 3.000 com teto de 50 nós o neat-python mediu mais rápido, então depende de se vamos treinar populações pequenas. Se não, descartar. |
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
| **F14** | Manutenção | Migrar o experimento "próximo valor" para o TensorNEAT | N1, N2 | D1 | M1 | [F3](#f3) | Médio | Médio | Alto | Bom |

<a id="f14"></a>
**F14 — Migrar o experimento "próximo valor" para o TensorNEAT.** O treino, o salvamento com retomada idêntica ao treino direto e o notebook de análise passam para o formato de genoma do TensorNEAT, rodando no WSL2. O treino `main` do neat-python (400 gerações, população 300) não é convertido: o experimento recomeça do zero no TensorNEAT, e o `main` antigo fica como referência de resultado (MSE 0,0114 no teste). O código do neat-python (treino, avaliador vetorizado, notebook) continua no repositório como régua de comparação, e o mesmo problema roda nos dois motores.

Plano: partir do `benchmarks/tensorneat_bench.py`, que já tem o problema e as ativações com os cortes do neat-python. O ambiente é um extra `tensorneat` do `pyproject.toml` (JAX com CUDA e o TensorNEAT fixado num commit), instalado pelo uv num venv Linux dentro do WSL. O TensorNEAT lê o mesmo `config/neat.cfg` do neat-python e traduz cada chave; as que não têm equivalente ficam listadas no código e na aula. O que não depende de motor (janelas, MSE por categoria, extrapolação, gráficos genéricos) sai do `neat_core/` para o pacote principal, e o lado TensorNEAT ganha o próprio pacote. Os tetos viram parâmetros do treino, gravados com ele: 50 nós (contando as 10 entradas), 100 conexões e espécies até metade da população, no máximo 400 (150 na população 300). O estado do algoritmo é salvo a cada geração com `State.save`, junto com o histórico (melhor genoma, MSE, espécies e tempo por geração), e a retomada precisa dar o mesmo resultado bit a bit que o treino direto. O notebook novo roda com o kernel do WSL, carrega um treino salvo e analisa o vencedor nas mesmas seções do atual. Critério, medido no treino que o usuário roda: o TensorNEAT, com a mesma configuração, chega a um MSE de teste da mesma ordem do `main` do neat-python (0,0114), com população 300 e 400 gerações, em 3 sementes; o resultado também se compara com a rede podada do F13 (MSE e conexões vivas).

---

## ✅ Concluído

| ID | Tipo | Resumo | Serve | D# | Marco |
| --- | --- | --- | --- | --- | --- |
| **F1** | Performance | Avaliador vetorizado: todas as janelas de uma vez | N2 | — | M1 |
| **F3** | Spike | Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU | N2 | D1 | M1 |
| **F10** | Feature | Parar o treino sozinho quando ele estagna | N5 | — | — |
| **F13** | Spike | Rede grande por gradiente + poda, como régua para o NEAT | N1 | — | M2 |

<a id="f1"></a>
**F1 — Avaliador vetorizado: todas as janelas de uma vez.** `network_predictions` (em `evaluator.py`) calcula cada neurônio sobre as 6.000 janelas de uma vez com numpy, na ordem de `node_evals` do neat-python e com as mesmas fórmulas de ativação (cortes e escalas iguais). O treino passou a avaliar no processo principal: com o avaliador novo, despachar genomas ao `ParallelEvaluator` custava mais que avaliá-los, e empacotar a config para os processos consumia números do contador de neurônios a cada genoma.

Medição (skill `performance-tuning`, código antigo num worktree, mediana de 30 gerações, 2 rodadas): por genoma, 12,2 ms → 0,10 ms (118×) nos 700 genomas do treino `main`; por geração, população 300: 0,87–1,05 s (6 núcleos) → 0,094 s (1 núcleo); 1.000: 3,6–4,2 s → 0,32–0,35 s; 3.000: 11,8 s → 1,17 s. Fitness: 693 de 700 genomas idênticos bit a bit, os outros 7 diferem em 1e-16. Pausar e continuar segue idêntico ao treino direto.

Limitação: com 3.000 genomas, metade da geração (0,55 s) já é especiação e reprodução do neat-python, fora do avaliador (F2).

<a id="f3"></a>
**F3 — Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU.** Mesmas 6.000 janelas de treino e 2.400 de teste, 100 gerações, 2 sementes por configuração; código e resultados em `benchmarks/`. Tempo é a mediana de segundos por geração, e MSE é o erro quadrático médio no teste (menor é melhor), sempre na ordem semente 1 · semente 2.

| Motor | População 1.000 | População 3.000 | População 10.000 |
| --- | --- | --- | --- |
| neat-python (CPU, um núcleo) | 0,45 · 0,45 s; MSE 0,0423 · 0,0357 | 3,1 · 3,7 s; MSE 0,0374 · 0,0187 | 39,0 · 42,4 s; MSE 0,0180 · 0,0372 |
| TensorNEAT, 50 nós, teto de 100 espécies | 1,86 · 1,95 s; MSE 0,0132 · 0,0493 | 5,9 · 6,0 s; MSE 0,0212 · 0,0196 | 19,9 · 20,1 s; MSE 0,0170 · 0,0203 |
| TensorNEAT, 50 nós, teto de 400 espécies | — | — | 29,4 · 29,3 s; MSE 0,0132 · 0,0149 |

Achados:

- Com especiação parecida (população 10.000), o TensorNEAT leva 46 min nas 100 gerações e o neat-python 54 e 58 min: vantagem de 1,2 a 1,6 vez.
- O custo por geração do TensorNEAT é quase fixo e cresce com os tetos de nós e de espécies: com 20 nós e 100 espécies, população 10.000 leva 6 s por geração. O do neat-python cresce com o treino, porque a especiação encarece a cada espécie: de 3,8 s (gerações 1–10) para 47 s (91–100).
- Com as vagas de espécie cheias, o TensorNEAT põe todo genoma sem espécie na última delas. Os tetos de 100 (populações 3.000 e 10.000) e de 400 (população 10.000) foram atingidos; o neat-python formou 101–109 e 351–365 espécies nas mesmas populações.
- O teto de nós do TensorNEAT conta as 10 entradas. A maior rede final do neat-python tinha 15 nós ocultos e de saída, ou 25 contando as entradas.
- Qualidade: o teto de 400 deu os dois menores MSE do benchmark, um indício com 2 sementes.

A decisão está em D1.

<a id="f10"></a>
**F10 — Parar o treino sozinho quando ele estagna.** O `train-next-value` aceita `--patience N`: o treino para, com o estado da última geração salvo, depois de N gerações sem o melhor genoma de todas melhorar. A contagem inclui as sessões anteriores, porque a geração da última melhora sai do histórico salvo no próprio estado; ao continuar um treino que já passou da paciência, o comando avisa e não roda nada. No `main`, a última melhora foi na geração 154 (na numeração do console do neat-python, que começa em 0), então com `--patience 100` ele teria parado no fim da geração 254, e as 145 gerações seguintes não melhoraram nada.

<a id="f13"></a>
**F13 — Rede grande por gradiente + poda, como régua para o NEAT.** Uma MLP 10-50-50-50-1 (tanh nas ocultas, saída identity, 5.550 conexões) treinada com Adam no PyTorch (CPU), com 40 das 200 sequências de treino como validação, e depois podada por magnitude (20% dos pesos vivos por rodada, retreino a cada rodada) até o erro de validação passar de 1,10 × o da rede cheia. As janelas são as do `.npz` do F3, que passou a guardar a categoria de cada janela de teste. Código em `benchmarks/dense_prune.py`, resultados em `benchmarks/results/dense_prune_seed{1,2,3}.json`.

Resultado, MSE de teste nas 2.400 janelas (menor é melhor), na ordem semente 1 · 2 · 3: rede cheia 0,00028 · 0,00012 · 0,00007; rede podada 0,00012 · 0,00004 · 0,00005, com 245 · 477 · 306 conexões vivas, depois de 14 · 11 · 13 rodadas de poda, em cerca de 2 minutos por semente. Réguas nas mesmas janelas: o `main` do NEAT faz 0,0114 com 4 conexões, as diferenças finitas fazem 0,0205. A rede podada erra 100 a 300 vezes menos que o NEAT, mas com 60 a 120 vezes mais conexões. Por categoria, o ganho vem das trigonométricas (600 janelas): 0,00030 · 0,00004 · 0,00009, contra 0,0819 das diferenças finitas, que acertam em cheio polinomiais, exponenciais e logarítmicas. A curva da poda não é monótona (na semente 2 a validação cai até a rodada 9 e volta a subir), e algumas rodadas batem o teto de 300 épocas; como o limite de 10% é relativo a um erro muito pequeno, o ponto de parada é ruidoso. A comparação com o TensorNEAT fica para o fecho do F14.

---

## 🚫 Descartado

| ID | Tipo | Resumo | Serve |
| --- | --- | --- | --- |
| **F4** | Spike | EvoX: evoluir só os pesos de uma rede de forma fixa | N1, N2 |

<a id="f4"></a>
**F4 — Descartado.** 🚫 O usuário quer evolução que descubra a topologia sozinha. O EvoX evolui os pesos de uma rede de forma fixa, escolhida antes por quem treina, que é justamente o que um problema novo não permite saber. Para afinar pesos de forma fixa, o gradiente comum já serve; a parte do EvoX que evolui topologia é o TensorNEAT, já coberto por F3.
