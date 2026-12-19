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

### F11 · arquivado em 2026-12-19

*Kanban:* Experimento aproximar f(x) · Feature · ✅ Concluído · atende N3 · marco M3

**F11 — Experimento aproximar f(x).** Segundo problema da grade: o modelo recebe x e prevê f(x), um treino por função, com qualquer método (`uv run train --problem fx --function <nome> --method neat|mlp --run <nome>`). As 8 funções do gerador têm uma instância fixa cada, com parâmetros sorteados por uma semente que depende só do nome da função; o treino usa 200 pontos com x de 0 a 40, "dentro" são os 199 pontos do meio entre os de treino e "fora" são 100 pontos de 40 a 60. x e y são normalizados pela média e pelo desvio do treino, e o MSE é medido em desvios-padrão do y de treino. A função fica gravada no treino: treino novo sem `--function`, retomada com outra função ou `--function` no próximo valor param com erro. O contrato do problema passou a dar conjuntos de teste nomeados ("teste" no próximo valor; "dentro" e "fora" no f(x)), e no f(x) cada ponto é o próprio grupo, então a validação da MLP sorteia 20% dos pontos. A régua é um polinômio de grau 4 por mínimos quadrados nos pontos de treino. O `notebooks/fx.ipynb` abre um treino: a função, a curva real contra a do modelo e a da régua com a faixa de treino sombreada, a tabela de MSE de treino, dentro e fora com o número de pontos, e as seções do método, que subiram para `neat_core` e `mlp_core` e servem aos dois notebooks.

Verificado em escala reduzida (cerca de 1 minuto no total): o `main` do próximo valor continua sem mudança e o notebook dele roda; treinos reduzidos do f(x) com NEAT (pausado e retomado), NEAT com Adam e MLP rodam, e o notebook roda nos três. Régua do polinômio, MSE dentro / fora: ~0 nos 4 polinômios, exponencial 1,0e-5 / 0,27, logaritmo 1,6e-3 / 8,9, seno 0,83 / 633, cosseno 0,85 / 103. Protocolo para o usuário no README: as 8 funções × NEAT puro, NEAT com 20 passos de Adam e MLP com poda, população 300, 400 gerações, semente 42. Critério, medido no treino que o usuário roda: MSE dentro e fora por função e método, contra a régua do polinômio.

### F12 · arquivado em 2026-12-19

*Kanban:* Busca simbólica (PySR) como método da grade · Feature · ✅ Concluído · atende N4 · marco M3

**F12 — Busca simbólica (PySR) como método da grade.** O experimento C virou o método `pysr` (`uv run train --problem <p> --method pysr --run <nome>`): o PySR recebe as entradas e os alvos de qualquer problema e devolve uma fórmula, com o vocabulário + − × ÷ potência sin cos exp log sqrt abs. Por padrão a busca roda num núcleo em modo determinístico (a mesma semente dá a mesma fórmula); `--parallel` usa todos os núcleos sem reprodutibilidade, e o modo fica gravado no treino. A busca anda em blocos de 10 iterações pelo `warm_start` e salva o estado depois de cada bloco: pausar e continuar dá a mesma busca que rodar direto. `--iterations` (padrão 100) diz quantas iterações rodam na sessão. O primeiro uso baixa e compila o Julia (uns 4 minutos). Cada função do gerador passou a ser uma expressão SymPy, a única definição dela: o numpy sai por `lambdify`, bit a bit igual ao código anterior, e cada instância sorteada tem a própria fórmula. "Achou a fórmula", para qualquer método no f(x): o modelo acerta a função real de x = 0 a 120 (três vezes o intervalo de treino, 2.401 pontos) com erro máximo abaixo de 0,01 desvio-padrão do y de treino. O notebook do f(x) mostra o veredito com o gráfico até 120 e, nos treinos de PySR, a fórmula real ao lado da achada (na escala real) e o hall da fama; o do próximo valor mostra a regra de recorrência achada.

Verificado em escala reduzida (uns 9 minutos, fora a instalação do Julia): os dados do gerador saem byte a byte iguais e o `main` continua sem mudança; no `quadratic`, 10 iterações acharam 0,1641·x² − 2,8103·x − 0,4458, a fórmula real (erro máximo 6e-12), e 5 + processo novo + 5 deram o mesmo hall da fama que 10 direto; no próximo valor, 10 iterações deram MSE de teste 0,0198, ao lado das diferenças finitas (0,0205); um NEAT reduzido dá "não achou"; os notebooks rodam em treinos de PySR e de NEAT. Protocolo para o usuário no README: as 8 funções do f(x) e o próximo valor, semente 42, modo determinístico. Critério, medido no treino que o usuário roda: em quantas das 8 funções o PySR achou a fórmula, e o MSE dentro e fora contra os outros métodos e a régua do polinômio.

### F15 · arquivado em 2026-12-19

*Kanban:* Grade problema × método: qualquer problema com qualquer método · Feature · ✅ Concluído · atende N1, N3, N4 · marco M3

**F15 — Grade problema × método: qualquer problema treinado com qualquer método.** Um problema é um conjunto de dados com o próprio jeito de medir o erro (entradas, alvos e o grupo de cada linha); um método é um jeito de treinar um modelo nesses dados, e todo modelo responde por `predict`, que é por onde as réguas e o notebook comparam métodos. O comando `uv run train --problem <problema> --method <método> --run <nome>` substitui o `train-next-value`, com opções comuns (`--seed`, `--minutes`) e as de cada método (NEAT: `--generations`, `--patience`, `--tune-steps`, `--tune-mode`, `--set`; MLP: `--hidden` e `--prune`/`--no-prune`); opção de outro método, método diferente do gravado ou opção diferente da gravada param com erro. Os treinos ficam em `runs/<problema>/<nome>/`, e o `main` existente abre sem mudança como próximo valor com NEAT. O problema define as entradas e o NEAT recebe `num_inputs` por cima do `config/neat.cfg`, que segue único. Entraram dois métodos: o NEAT (com e sem a afinação por gradiente) e a MLP com poda, que saiu do benchmark e ganhou pausa e retomada, com o `benchmarks/dense_prune.py` usando o método. O notebook do próximo valor abre um treino de cada vez, com as seções gerais para qualquer método, evolução, espécies e DNA nos treinos de NEAT e a curva da poda nos de MLP.

Verificado em escala reduzida (uns 2 minutos no total): o NEAT pelo comando novo dá o mesmo histórico e a mesma população, bit a bit, que o código anterior, direto e pausado no meio; o `main` copiado e retomado por 2 gerações bate com a referência e o arquivo original não mudou; a MLP pausada três vezes dá o mesmo treino que a direta; a tabela de MSE do `main` contra as réguas bate até a precisão numérica; o notebook roda de ponta a ponta num treino de NEAT e num de MLP; e o `dense_prune.py` reduzido reproduz os campos e as réguas do JSON anterior. Critério, medido no treino que o usuário roda: o `dense_prune.py` completo reproduzindo o MSE de teste de 0,00004 a 0,00012 da rede podada.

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

### F14 · arquivado em 2026-12-19

*Kanban:* Migrar o experimento "próximo valor" para o TensorNEAT · Manutenção · 🚫 Descartado · atende N1, N2

**F14 — Descartado.** 🚫 O TensorNEAT foi abandonado (D2): o repositório saiu do GitHub e o pacote não está no PyPI, então não instala de forma reprodutível; no i9-12900KF o neat-python faz a mesma conta 2,0 vezes mais rápido e projeta uns 19,5 s por geração na população 10.000, contra 29,4 s do TensorNEAT com teto de 400 espécies na mesma placa; e o neat-python não tem teto de nós, conexões nem espécies. A afinação por gradiente, que justificava a rede em JAX, já roda no neat-python (F5). O `benchmarks/tensorneat_bench.py` e os resultados do F3 ficam no repositório como registro do benchmark.

## Marcos

### M2 · arquivado em 2026-12-05

*Marco:* Pesos afinados por gradiente · serve N1 · itens F13, F5

> **Objetivo:** Saber quanto o ajuste de pesos por gradiente melhora o NEAT, medido contra uma rede grande treinada por gradiente e podada.

### M3 · arquivado em 2026-12-19

*Marco:* Os outros dois experimentos · serve N3, N4 · itens F15, F11, F12

> **Objetivo:** Aproximar f(x) e descobrir a fórmula, com o motor e o ajuste de pesos que os marcos anteriores escolherem.

## Decisões

### D1 · arquivado em 2026-12-19

*Glossário:* Motor de NEAT para populações grandes · 🔁

### D1 — Motor de NEAT para populações grandes
**Status:** 🔁 Revista (ver D2)

**Decisão:** TensorNEAT (JAX na GPU, dentro do WSL2), com teto de 400 espécies na população de 10.000. O teto de nós, que conta as 10 entradas, é parâmetro de cada experimento.
**Por quê:** no benchmark F3 ele roda de 1,2 a 1,6 vez mais rápido que o neat-python com especiação parecida e população 10.000, e a rede em JAX é diferenciável, o que o ajuste de pesos por gradiente (F5) precisa. Em população 1.000 e 3.000 o benchmark mediu só o teto de 100 espécies, em que o neat-python é mais rápido com 50 nós.
**Consequências:** treino, salvamento e notebook passam para o formato de genoma do TensorNEAT. Os tetos são fixos durante o treino: com as vagas de espécie cheias, os genomas sem espécie vão todos para a última, então o número de espécies é acompanhado e o teto fica acima dele.
**Nota (2026-12-05):** o repositório do TensorNEAT no GitHub responde 404 desde 2026-12-03 e o pacote não está no PyPI, então ele não instala de forma reprodutível. Enquanto isso, o neat-python segue como motor dos experimentos, o F14 fica sem prioridade e o ajuste de pesos por gradiente (F5) roda sobre o neat-python, na CPU. A decisão volta à mesa quando o repositório voltar ou com um novo benchmark na próxima máquina, porque no F3 o neat-python já era mais rápido em população de até 3.000 com 50 nós, e ele não tem teto de tamanho de rede.
