# Function Predictor

Redes neurais evoluídas com NEAT (*NeuroEvolution of Augmenting Topologies*) para prever o próximo valor de sequências geradas por funções matemáticas desconhecidas.

```text
Entrada: [1, 4, 9, 16, 25, 36, 49, 64, 81, 100]
Saída esperada: 121
```

A rede vê só a janela de valores e nunca a fórmula. O NEAT evolui ao mesmo tempo os pesos e a forma da rede (quantos neurônios, quais ligações), começando de redes mínimas.

## Experimento atual: janela → próximo valor

- **Janela:** 10 valores consecutivos (`WINDOW_SIZE` em `problems/next_value/windows.py`), normalizados pela média e pelo desvio-padrão da própria janela.
- **Alvo:** o 11º valor, na mesma escala.
- **Nota da rede (fitness):** 1 / (1 + MSE), em que MSE é o erro quadrático médio das previsões. Vai de 0 (péssimo) a 1 (perfeito).
- **Régua:** três preditores fixos (repetir o último valor, seguir a reta dos dois últimos, filtro de diferenças finitas de grau 4). A rede só aprendeu algo útil se bater esses três.

Famílias de funções, com parâmetros sorteados a cada sequência:

| Família | Funções |
|---|---|
| Polinomial | linear, quadrática, cúbica, quártica |
| Exponencial | a·e^(b·x) + c |
| Logarítmica | a·ln(b·x + c) + d |
| Trigonométrica | seno, cosseno |

A aula [docs/NEAT_GUIDE.md](docs/NEAT_GUIDE.md) explica o NEAT do zero, cada chave do `neat.cfg`, como ler as métricas e por que os polinômios têm uma solução exata que a rede pode redescobrir.

## Como rodar

Requer [uv](https://docs.astral.sh/uv/).

```bash
uv sync                    # cria o .venv com Python 3.13 e instala o pacote em modo editável (inclui o PyTorch, usado na afinação)
```

**1. Treinar no terminal.** Um comando só treina qualquer método em qualquer problema: `--problem` escolhe o problema, `--method` o método e `--run` o nome do treino (padrão `main`). O console mostra o andamento. `uv run train` sozinho, num terminal, abre o modo guiado: um passo a passo (problema, função, método, treino novo ou continuar, opções, duração) que mostra o comando equivalente e pergunta "Rodar?".

```bash
uv run train --problem next-value --method neat --run main     # treina até o Ctrl+C ou até o fitness_threshold do cfg
uv run train --problem next-value --method neat --generations 100   # roda mais 100 gerações e para
uv run train --problem next-value --method neat --patience 100      # para depois de 100 gerações sem melhorar
uv run train --problem next-value --method neat --run trig          # outro treino, em outra pasta
uv run train --problem next-value --method neat --minutes 30        # para depois de 30 minutos de relógio
uv run train --problem next-value --method neat --tune-steps 20     # afina os pesos de cada genoma com 20 passos de Adam
uv run train --problem next-value --method neat --seed 1 --set conn_add_prob=0.8   # semente e chaves do cfg
uv run train --problem next-value --method mlp --run rede_podada    # rede 10-50-50-50-1 com Adam, podada por magnitude
uv run train --problem next-value --method mlp --run rede_cheia --no-prune --hidden 30,30   # só a rede cheia, outra forma
uv run train --problem next-value --method pysr --run formula       # busca simbólica: devolve uma fórmula, não uma rede
uv run train --problem fx --function quadratic --method pysr --run quadratic_pysr --iterations 40
```

**O primeiro uso do PySR baixa o Julia.** O PySR roda por baixo na linguagem Julia. Na primeira vez que o método `pysr` carrega, o `juliapkg` (instalado com o PySR) baixa o Julia e os pacotes dele para dentro do `.venv` (cerca de 1 GB) e para a pasta `.julia` do usuário (cerca de 350 MB). Leva alguns minutos e só acontece uma vez, com internet; depois o PySR carrega em alguns segundos. Os métodos `neat` e `mlp` não carregam o Julia.

O estado inteiro é salvo a cada passo em `runs/<problema>/<run>/state.pkl` (o próximo valor usa `runs/next_value/`, o f(x) usa `runs/fx/`): a cada geração no NEAT, a cada época na MLP e a cada bloco de 10 iterações no PySR. `Ctrl+C` pausa, e rodar o mesmo comando de novo continua do último passo completo, inclusive depois de desligar o PC. Pausar e continuar dá exatamente o mesmo treino que rodar direto (no PySR, no modo padrão, que é o determinístico). O método fica gravado no treino: continuar com outro `--method` para com erro.

| Opção | O que faz |
|---|---|
| `--problem next-value\|fx` | O problema. |
| `--function NOME` | f(x): a função a aproximar (`linear`, `quadratic`, `cubic`, `quartic`, `exponential`, `logarithmic`, `sine`, `cosine`). Obrigatória num treino novo e gravada nele: continuar com outra função para com erro. |
| `--method neat\|mlp\|pysr` | O método. |
| `--run NOME` | O nome do treino, que vira a pasta em `runs/<problema>/` (padrão `main`). |
| `--seed N` | A semente do treino. No NEAT é a chave `seed` do cfg (com `--set seed=` diferente, para com erro); na MLP, a semente dos pesos, da validação e do embaralhamento; no PySR, a semente da busca (padrão 42). |
| `--minutes M` | Para depois de M minutos de relógio, somando as sessões do mesmo treino (os três métodos; o PySR para depois do bloco de 10 iterações que passa do limite). |
| `--generations N` | NEAT: roda mais N gerações nesta sessão e para. |
| `--patience N` | NEAT: para depois de N gerações sem o melhor genoma melhorar, contando as sessões anteriores. |
| `--tune-steps N` | NEAT: antes do fitness, dá N passos de Adam nos pesos e bias de cada genoma. `0` (o padrão) é o NEAT puro. |
| `--tune-mode lamarckian\|baldwinian` | NEAT: o que fazer com os pesos afinados (padrão `lamarckian`); só vale com `--tune-steps` maior que 0. |
| `--set chave=valor` | NEAT: sobrepõe uma chave do `config/neat.cfg` e do preset, sem mexer nos arquivos, pelo nome da chave. Repetível. |
| `--preset explore\|refine` | NEAT: usa a configuração pronta de `config/presets/<nome>.cfg` (só as chaves que diferem do cfg base) por cima do `config/neat.cfg`. |
| `--new-phase` | NEAT: ao continuar um treino, abre uma fase nova na geração atual, só com o `--preset`, o `--set` e a afinação pedidos. Sem ela, continuar com valores diferentes dos gravados na fase para com erro. Receita "explorar e depois refinar" na [seção 8.5](docs/NEAT_GUIDE.md#85-presets-e-fases-configurações-prontas-e-a-troca-no-meio-do-treino). |
| `--hidden 50,50,50` | MLP: tamanhos das camadas ocultas. |
| `--prune` / `--no-prune` | MLP: com poda (o padrão) ou só a rede cheia. |
| `--iterations N` | PySR: roda mais N iterações nesta sessão e para (padrão 100, o padrão do PySR). |
| `--parallel` | PySR: usa todos os núcleos. Fica mais rápido e perde a reprodutibilidade: o mesmo comando dá fórmulas diferentes. O padrão é um núcleo e determinístico (a mesma semente dá a mesma fórmula). O modo fica gravado no treino: continuar no outro modo para com erro. |

Uma opção de outro método ou de outro problema para com erro (`--tune-steps` com `--method mlp`, `--function` com `--problem next-value`, por exemplo). As opções do método ficam gravadas no treino: continuar sem passá-las usa as gravadas, e continuar com valores diferentes para com erro e mostra os dois. A aula explica a afinação ([seção 8](docs/NEAT_GUIDE.md#8-afinação-por-gradiente-neat--adam)).

**A MLP com poda.** Treina uma rede tanh com Adam, parando quando o erro de validação (40 das 200 sequências, separadas inteiras) deixa de melhorar por 20 épocas. Depois zera 20% dos pesos vivos de menor valor absoluto, retreina com eles zerados e repete, até o erro de validação passar de 1,10 vezes o da rede cheia. A rede escolhida é a última antes disso. É a régua de rede podada do benchmark, agora como método com pausa e retomada.

**A busca simbólica (PySR).** Em vez de treinar uma rede, evolui fórmulas: árvores de operações sobre as entradas e constantes, com `+ − × ÷ ^` e `sin cos exp log sqrt abs`. A cada tamanho de fórmula guarda a de menor erro (o hall da fama), e o modelo é a equação que o PySR escolhe dele (a que mais reduz o erro por tamanho a mais). Uma iteração é um ciclo de evolução das populações; o padrão de 100 iterações é o do PySR, e o treino anda em blocos de 10, salvando o estado (o regressor com as populações do Julia) depois de cada bloco. Os arquivos do PySR (hall da fama em CSV e cópias de segurança) ficam na pasta do treino, ao lado do `state.pkl`.

**Comparar a afinação por gradiente (4 braços).** População 300 (o `pop_size` do cfg) e 20 passos de Adam, 400 gerações por braço, em 3 sementes. Cada braço roda no seu `--run`, e dá para rodar vários ao mesmo tempo, um por núcleo. Comandos para a semente 42:

```bash
# 1. NEAT puro
uv run train --problem next-value --method neat --run neat_s42 --generations 400 --seed 42 --set no_fitness_termination=True
# 2. Baldwiniana: o fitness vem dos pesos afinados, o genoma guarda os pesos de antes
uv run train --problem next-value --method neat --run baldwin_s42 --generations 400 --tune-steps 20 --tune-mode baldwinian --seed 42 --set no_fitness_termination=True
# 3. Lamarckiana: os pesos afinados voltam ao genoma e passam para os filhos
uv run train --problem next-value --method neat --run lamarck_s42 --generations 400 --tune-steps 20 --tune-mode lamarckian --seed 42 --set no_fitness_termination=True
# 4. Divisão de trabalho: lamarckiana com mais mutação de estrutura e menos de pesos
uv run train --problem next-value --method neat --run division_s42 --generations 400 --tune-steps 20 --tune-mode lamarckian --seed 42 --set no_fitness_termination=True --set conn_add_prob=0.8 --set node_add_prob=0.5 --set activation_mutate_rate=0.3 --set weight_mutate_rate=0.2
```

Para as sementes 1 e 2, troque `42` por `1` e por `2`, no `--seed` e no sufixo do `--run`. O `no_fitness_termination=True` desliga a parada pelo `fitness_threshold` (0,995), que a afinação alcança mais cedo: todos os braços rodam as mesmas 400 gerações.

O NEAT puro roda também pelo mesmo tempo de relógio do braço mais lento, para comparar o que cada método faz com o mesmo tempo de máquina. O tempo gasto por um treino fica gravado nele (em minutos):

```bash
uv run python -c "from function_predictor.neat_core import load_state; print(load_state('runs/next_value/division_s42/state.pkl').elapsed_seconds / 60)"
uv run train --problem next-value --method neat --run neat_time_s42 --minutes <minutos do braço mais lento> --seed 42 --set no_fitness_termination=True
```

No notebook, troque `RUN` em cada braço e compare o MSE de teste, as espécies por geração e o tamanho do genoma.

**2. Analisar no notebook.** O notebook não treina: carrega o estado salvo, de qualquer método, e faz os gráficos.

```bash
uv run jupyter notebook    # abre o notebooks/next_value.ipynb ou o notebooks/fx.ipynb
```

Cada problema tem o seu notebook (`next_value.ipynb` e `fx.ipynb`). Rode a célula **Setup** (ela escolhe o treino em `RUN`) e depois qualquer seção, na ordem que quiser. Dados, tabela contra as réguas, erro de um passo e extrapolação valem para qualquer método; a evolução e o DNA são do NEAT, a MLP mostra a curva da poda e o PySR mostra a fórmula achada e o hall da fama.

Verificação do código:

```bash
uv run ruff check .
uv run pyright
```

## Experimento: aproximar f(x)

O mesmo comando treina um segundo problema: a rede recebe um único número, o x, e prevê f(x), sem ver a fórmula. Um treino por função, com qualquer método:

```bash
uv run train --problem fx --function sine --method neat --run sine_neat
uv run train --problem fx --function quadratic --method mlp --run quadratic_mlp
uv run train --problem fx --function quadratic --method pysr --run quadratic_pysr
```

- **Funções:** as 8 do gerador, uma instância de cada, com parâmetros sorteados uma vez por uma semente fixa (a mesma função tem sempre os mesmos parâmetros).
- **Treino:** 200 pontos com x de 0 a 40.
- **Dentro:** os 199 pontos do meio entre dois pontos de treino vizinhos, que o modelo nunca vê. Medem se ele aprendeu a curva ou decorou os 200 pontos.
- **Fora:** 100 pontos com x de 40 a 60, na mesma densidade do treino. Medem se ele continua a curva depois do fim dos dados.
- **Normalização:** x e y pela média e pelo desvio-padrão dos 200 pontos de treino (os pontos de dentro e de fora usam os mesmos números). O MSE é medido no y normalizado: em desvios-padrão do y de treino, em que 0,01 é um erro típico de 0,1 desvio (bom) e 1 é o erro de chutar a média do treino (ruim).
- **Régua:** um polinômio de grau 4 ajustado por mínimos quadrados nos 200 pontos de treino. Ele é exato nos polinômios e não tem chance nas senoides fora do intervalo.

**Protocolo: 8 funções × 3 braços.** População 300 (o `pop_size` do cfg), 400 gerações nos braços do NEAT e semente 42. Os três braços de cada função são NEAT puro, NEAT com 20 passos de Adam por genoma e MLP com poda; o nome do treino diz função e braço (`sine_neat`, `sine_adam`, `sine_mlp`). Num PowerShell, na raiz do projeto:

```powershell
$functions = "linear", "quadratic", "cubic", "quartic", "exponential", "logarithmic", "sine", "cosine"
foreach ($f in $functions) {
    # 1. NEAT puro
    uv run train --problem fx --function $f --method neat --run "${f}_neat" --generations 400 --seed 42 --set no_fitness_termination=True
    # 2. NEAT com Adam: 20 passos de Adam nos pesos de cada genoma antes do fitness
    uv run train --problem fx --function $f --method neat --run "${f}_adam" --generations 400 --tune-steps 20 --seed 42 --set no_fitness_termination=True
    # 3. MLP 1-50-50-50-1 com poda por magnitude
    uv run train --problem fx --function $f --method mlp --run "${f}_mlp" --seed 42
}
```

O `no_fitness_termination=True` desliga a parada pelo `fitness_threshold` do cfg: os dois braços do NEAT rodam as mesmas 400 gerações. Cada treino pode ser pausado com `Ctrl+C` e continuado pelo mesmo comando.

**Protocolo: busca simbólica (PySR).** Uma busca por função, semente 42, modo determinístico (o padrão), 100 iterações (o padrão do PySR). O nome do treino é `<função>_pysr`.

```powershell
$functions = "linear", "quadratic", "cubic", "quartic", "exponential", "logarithmic", "sine", "cosine"
foreach ($f in $functions) {
    uv run train --problem fx --function $f --method pysr --run "${f}_pysr" --iterations 100 --seed 42
}
```

No próximo valor, o mesmo método (um treino, também semente 42 e determinístico):

```bash
uv run train --problem next-value --method pysr --run pysr --iterations 100 --seed 42
```

**Achou a fórmula?** Em qualquer método do f(x), o treino achou a fórmula quando o modelo acerta a função real de x = 0 a x = 120 (três vezes o intervalo de treino), em 2.401 pontos, com erro máximo menor que 0,01 (1% do desvio-padrão do y de treino). O critério olha os valores, não a forma da expressão, e um valor infinito ou NaN conta como não achou. A seção 4 do `notebooks/fx.ipynb` dá o veredito, o erro máximo e o gráfico até 120, e a seção 5 traz, num treino PySR, a fórmula real ao lado da achada e o hall da fama. O resultado do protocolo é a contagem "em N de 8 funções o PySR achou a fórmula".

**Critério.** Para cada função e cada método, o MSE dentro e fora do treino contra o MSE dentro e fora da régua do polinômio. No `notebooks/fx.ipynb`, troque `RUN` por cada treino (`sine_neat`, `sine_adam`, `sine_mlp`, …) e leia a seção 3, que traz o MSE de treino, dentro e fora do modelo e da régua, com o número de pontos de cada conjunto. Para o PySR, some também o veredito da seção 4 nas 8 funções (`<função>_pysr`) e compare o MSE dentro e fora dele com o dos outros métodos e o da régua do polinômio.

## Estrutura

```text
config/neat.cfg                  configuração do NEAT (explicada na aula; vale para qualquer problema)
docs/NEAT_GUIDE.md               a aula
notebooks/next_value.ipynb       análise de um treino do próximo valor, de qualquer método (só carrega, não treina)
notebooks/fx.ipynb               análise de um treino do f(x), de qualquer método (só carrega, não treina)
benchmarks/                      régua da rede podada (dense_prune.py) e comparação de motores do NEAT
src/function_predictor/
  generators/                    as famílias de funções, escritas como fórmulas SymPy (a função numpy sai da fórmula)
  datasets.py                    sequências e dataset balanceado por função
  problem.py                     o conjunto de dados (entradas, alvos, grupos) e o contrato de um problema
  model.py                       o contrato de um modelo treinado (`predict`) e as réguas como fórmulas
  run_state.py                   gravar e ler o estado de um treino, e o caminho em `runs/`
  train.py                       o comando `train`
  problems/
    next_value/                  o problema janela → próximo valor: dados, janelas, réguas e gráficos
    fx/                          o problema f(x): a curva de cada função, a normalização, a régua do polinômio, o critério "achou a fórmula" e os gráficos
  methods/
    neat_method.py               o método NEAT (com e sem afinação)
    mlp_method.py                o método MLP com poda
    pysr_method.py               o método PySR (busca simbólica)
  neat_core/
    evaluator.py                 fitness e rede calculada em todas as linhas de uma vez
    trainer.py                   treino, salvar e retomar o estado a cada geração
    tuner.py                     afinação por gradiente (Adam em PyTorch) dos pesos de cada genoma
    visualizer.py                gráficos de evolução, pesos e topologia
  mlp_core/
    trainer.py                   treino e poda, salvar e retomar o estado a cada época
    state.py                     hiperparâmetros, configuração e estado salvo
    visualizer.py                curva da poda
  pysr_core/
    trainer.py                   busca em blocos de iterações, salvar e retomar o estado a cada bloco
    state.py                     operadores, tamanho do bloco, configuração e estado salvo
    visualizer.py                resumo do treino e hall da fama
runs/<problema>/<run>/state.pkl  estado de cada treino (fora do git)
```

## Roteiro

1. **Janela → próximo valor** (NEAT): atual.
2. **Aproximar f(x)** (código e protocolo prontos, na seção acima): uma rede por função, com entrada x e saída f(x). Mostra o teorema da aproximação universal na prática: uma rede acerta bem dentro do intervalo em que foi treinada e erra fora dele, porque aprende a forma da curva, não a fórmula.
3. **Descobrir a fórmula** (regressão simbólica com o [PySR](https://github.com/MilesCranmer/PySR), código e protocolo prontos, nas seções acima): a busca devolve uma expressão como `3x² + 1`, que resolve os dois anteriores de forma exata, desde que a fórmula real caiba no vocabulário de operações da busca.
