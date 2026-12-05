<!-- MANTIDO POR scripts/roadmap.py (skill feature-roadmap) -- entradas chegam só pelo comando `archive`. -->

# Arquivo morto — Roadmap do Function Predictor

> Itens encerrados que saíram de [DECISIONS.md](DECISIONS.md) e do roadmap pelo comando `archive`, com o bloco do porquê e o card do kanban como estavam: itens concluídos ou descartados, decisões substituídas, marcos entregues, necessidades que o usuário deu por atendidas. O argumento de cada descarte mora aqui: um item novo é procurado neste arquivo antes de ser proposto.

## Itens concluídos

### F1 · arquivado em 2026-12-05

*Kanban:* Avaliador vetorizado: todas as janelas de uma vez · Performance · ✅ Concluído · atende N2 · marco M1 · dependência de F6, F9, F2

**F1 — Avaliador vetorizado: todas as janelas de uma vez.** `network_predictions` (em `evaluator.py`) calcula cada neurônio sobre as 6.000 janelas de uma vez com numpy, na ordem de `node_evals` do neat-python e com as mesmas fórmulas de ativação (cortes e escalas iguais). O treino passou a avaliar no processo principal: com o avaliador novo, despachar genomas ao `ParallelEvaluator` custava mais que avaliá-los, e empacotar a config para os processos consumia números do contador de neurônios a cada genoma.

Medição (skill `performance-tuning`, código antigo num worktree, mediana de 30 gerações, 2 rodadas): por genoma, 12,2 ms → 0,10 ms (118×) nos 700 genomas do treino `main`; por geração, população 300: 0,87–1,05 s (6 núcleos) → 0,094 s (1 núcleo); 1.000: 3,6–4,2 s → 0,32–0,35 s; 3.000: 11,8 s → 1,17 s. Fitness: 693 de 700 genomas idênticos bit a bit, os outros 7 diferem em 1e-16. Pausar e continuar segue idêntico ao treino direto.

Limitação: com 3.000 genomas, metade da geração (0,55 s) já é especiação e reprodução do neat-python, fora do avaliador (F2).

### F3 · arquivado em 2026-12-05

*Kanban:* Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU · Spike · ✅ Concluído · atende N2 · decisões D1 · marco M1 · dependência de F14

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

### F5 · arquivado em 2026-12-05

*Kanban:* Afinar por gradiente os pesos de cada genoma durante a evolução · Spike · ✅ Concluído · atende N1 · decisões D1 · marco M2

**F5 — Afinar por gradiente os pesos de cada genoma durante a evolução.** Implementado sobre o neat-python: cada genoma avaliado pode ganhar N passos de Adam (PyTorch na CPU, float64, taxa 0,01) nos próprios pesos e bias, nas janelas de treino, antes de receber o fitness; fica o melhor dos N+1 conjuntos de pesos (o original incluído), então a afinação nunca piora um genoma. O `train-next-value` ganhou `--tune-steps N` (0 é o NEAT puro, igual bit a bit ao código anterior), `--tune-mode lamarckian|baldwinian`, `--set chave=valor` (repetível) e `--minutes M`; os quatro ficam gravados no treino, a retomada com valores diferentes para com erro, e pausar e continuar dá o mesmo treino bit a bit nos dois modos. Na lamarckiana, os pesos afinados voltam ao genoma dentro de `weight_min_value`/`weight_max_value` do cfg. O notebook analisa o treino baldwiniano com a rede afinada (vencedor e curva de erro), e o PyTorch virou dependência principal, carregado só quando um treino afina.

Verificado em escala reduzida (população 50, poucas gerações, uma semente, uns 7 minutos no total): mesmo MSE no PyTorch e no numpy (diferença de 6e-15), nenhum de 300 genomas piorou com a afinação, a geração de 300 genomas vai de 0,3 s para uns 5 s com 20 passos, o treino `main` antigo carrega sem mudança e o notebook roda de ponta a ponta no `main` e num treino baldwiniano.

Protocolo para o usuário, com os comandos no README: quatro braços (NEAT puro, baldwiniana, lamarckiana e divisão de trabalho), população 300, 20 passos, 400 gerações com `no_fitness_termination=True`, mais o NEAT puro pelo tempo de relógio do braço mais lento, nas sementes 42, 1 e 2. Critério, medido no treino que o usuário roda: MSE de teste de cada braço contra o NEAT puro, o `main` (0,0114), as diferenças finitas (0,0205) e a rede podada do F13 (0,00004 a 0,00012), e o número de espécies por geração.

### F10 · arquivado em 2026-12-05

*Kanban:* Parar o treino sozinho quando ele estagna · Feature · ✅ Concluído · atende N5

**F10 — Parar o treino sozinho quando ele estagna.** O `train-next-value` aceita `--patience N`: o treino para, com o estado da última geração salvo, depois de N gerações sem o melhor genoma de todas melhorar. A contagem inclui as sessões anteriores, porque a geração da última melhora sai do histórico salvo no próprio estado; ao continuar um treino que já passou da paciência, o comando avisa e não roda nada. No `main`, a última melhora foi na geração 154 (na numeração do console do neat-python, que começa em 0), então com `--patience 100` ele teria parado no fim da geração 254, e as 145 gerações seguintes não melhoraram nada.

### F13 · arquivado em 2026-12-05

*Kanban:* Rede grande por gradiente + poda, como régua para o NEAT · Spike · ✅ Concluído · atende N1 · marco M2

**F13 — Rede grande por gradiente + poda, como régua para o NEAT.** Uma MLP 10-50-50-50-1 (tanh nas ocultas, saída identity, 5.550 conexões) treinada com Adam no PyTorch (CPU), com 40 das 200 sequências de treino como validação, e depois podada por magnitude (20% dos pesos vivos por rodada, retreino a cada rodada) até o erro de validação passar de 1,10 × o da rede cheia. As janelas são as do `.npz` do F3, que passou a guardar a categoria de cada janela de teste. Código em `benchmarks/dense_prune.py`, resultados em `benchmarks/results/dense_prune_seed{1,2,3}.json`.

Resultado, MSE de teste nas 2.400 janelas (menor é melhor), na ordem semente 1 · 2 · 3: rede cheia 0,00028 · 0,00012 · 0,00007; rede podada 0,00012 · 0,00004 · 0,00005, com 245 · 477 · 306 conexões vivas, depois de 14 · 11 · 13 rodadas de poda, em cerca de 2 minutos por semente. Réguas nas mesmas janelas: o `main` do NEAT faz 0,0114 com 4 conexões, as diferenças finitas fazem 0,0205. A rede podada erra 100 a 300 vezes menos que o NEAT, mas com 60 a 120 vezes mais conexões. Por categoria, o ganho vem das trigonométricas (600 janelas): 0,00030 · 0,00004 · 0,00009, contra 0,0819 das diferenças finitas, que acertam em cheio polinomiais, exponenciais e logarítmicas. A curva da poda não é monótona (na semente 2 a validação cai até a rodada 9 e volta a subir), e algumas rodadas batem o teto de 300 épocas; como o limite de 10% é relativo a um erro muito pequeno, o ponto de parada é ruidoso. A comparação com o TensorNEAT fica para o fecho do F14.

## Itens descartados

### F4 · arquivado em 2026-12-05

*Kanban:* EvoX: evoluir só os pesos de uma rede de forma fixa · Spike · 🚫 Descartado · atende N1, N2

**F4 — Descartado.** 🚫 O usuário quer evolução que descubra a topologia sozinha. O EvoX evolui os pesos de uma rede de forma fixa, escolhida antes por quem treina, que é justamente o que um problema novo não permite saber. Para afinar pesos de forma fixa, o gradiente comum já serve; a parte do EvoX que evolui topologia é o TensorNEAT, já coberto por F3.

### F6 · arquivado em 2026-12-05

*Kanban:* Sair do platô: mutação fina × radiação · Spike · 🚫 Descartado · atende N1

**F6 — Descartado.** 🚫 São só treinos com o cfg mudado (--set e --run já cobrem); o usuário roda por conta própria quando quiser, sem código novo.

### F9 · arquivado em 2026-12-05

*Kanban:* Confirmar resultados e calibração com várias sementes · Spike · 🚫 Descartado · atende N1

**F9 — Descartado.** 🚫 São só treinos com o cfg mudado (--set e --run já cobrem); o usuário roda por conta própria quando quiser, sem código novo.

### F7 · arquivado em 2026-12-05

*Kanban:* Treinar só com senoides · Spike · 🚫 Descartado · atende N1

**F7 — Descartado.** 🚫 O usuário tirou do roadmap os experimentos de treino do próximo valor; o foco passa aos outros dois experimentos (f(x) e fórmula).

### F8 · arquivado em 2026-12-05

*Kanban:* Rede que corrige as diferenças finitas (residual) · Spike · 🚫 Descartado · atende N1

**F8 — Descartado.** 🚫 O usuário tirou do roadmap os experimentos de treino do próximo valor; o foco passa aos outros dois experimentos (f(x) e fórmula).

## Marcos

### M2 · arquivado em 2026-12-05

*Marco:* Pesos afinados por gradiente · serve N1 · itens F13, F5

> **Objetivo:** Saber quanto o ajuste de pesos por gradiente melhora o NEAT, medido contra uma rede grande treinada por gradiente e podada.
