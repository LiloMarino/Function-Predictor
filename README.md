# Function Predictor (NEAT)

Redes neurais evoluídas com NEAT (*NeuroEvolution of Augmenting Topologies*) para prever o próximo valor de sequências geradas por funções matemáticas desconhecidas.

```text
Entrada: [1, 4, 9, 16, 25, 36, 49, 64, 81, 100]
Saída esperada: 121
```

A rede vê só a janela de valores e nunca a fórmula. O NEAT evolui ao mesmo tempo os pesos e a forma da rede (quantos neurônios, quais ligações), começando de redes mínimas.

## Experimento atual: janela → próximo valor

- **Janela:** 10 valores consecutivos (`num_inputs` em `config/neat.cfg`), normalizados pela média e pelo desvio-padrão da própria janela.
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

**1. Treinar no terminal.** O console mostra cada geração: fitness, espécies e tempo.

```bash
uv run train-next-value                   # treina até o Ctrl+C ou até o fitness_threshold do cfg
uv run train-next-value --generations 100 # roda mais 100 gerações e para
uv run train-next-value --patience 100    # para sozinho depois de 100 gerações sem melhorar
uv run train-next-value --run trig        # outro treino, em outra pasta
uv run train-next-value --minutes 30      # para depois de 30 minutos de relógio
uv run train-next-value --tune-steps 20   # afina os pesos de cada genoma com 20 passos de Adam
uv run train-next-value --set seed=1 --set conn_add_prob=0.8   # sobrepõe chaves do cfg
```

O estado inteiro (população, espécies, sorteios, histórico e melhor genoma) é salvo a cada geração em `runs/next_value/<run>/state.pkl`. `Ctrl+C` pausa, e rodar o mesmo comando de novo continua da última geração completa, inclusive depois de desligar o PC. Pausar e continuar dá exatamente o mesmo treino que rodar direto.

| Flag | O que faz |
|---|---|
| `--generations N` | Roda mais N gerações nesta sessão e para. |
| `--patience N` | Para depois de N gerações sem o melhor genoma melhorar, contando as sessões anteriores. |
| `--minutes M` | Para depois de M minutos de relógio, somando as sessões do mesmo treino. |
| `--tune-steps N` | Antes do fitness, dá N passos de Adam nos pesos e bias de cada genoma. `0` (o padrão) é o NEAT puro. |
| `--tune-mode lamarckian\|baldwinian` | O que fazer com os pesos afinados (padrão `lamarckian`); só vale com `--tune-steps` maior que 0. |
| `--set chave=valor` | Sobrepõe uma chave do `config/neat.cfg` sem mexer no arquivo, pelo nome da chave (`--set seed=1`). Repetível. |

`--tune-steps`, `--tune-mode` e `--set` ficam gravados no treino. Continuar sem passá-los usa os gravados; continuar com valores diferentes para com erro e mostra os dois. A aula explica a afinação ([seção 8](docs/NEAT_GUIDE.md#8-afinação-por-gradiente-neat--adam)).

**Comparar a afinação por gradiente (4 braços).** População 300 (o `pop_size` do cfg) e 20 passos de Adam, 400 gerações por braço, em 3 sementes. Cada braço roda no seu `--run`, e dá para rodar vários ao mesmo tempo, um por núcleo. Comandos para a semente 42:

```bash
# 1. NEAT puro
uv run train-next-value --run neat_s42 --generations 400 --set seed=42 --set no_fitness_termination=True
# 2. Baldwiniana: o fitness vem dos pesos afinados, o genoma guarda os pesos de antes
uv run train-next-value --run baldwin_s42 --generations 400 --tune-steps 20 --tune-mode baldwinian --set seed=42 --set no_fitness_termination=True
# 3. Lamarckiana: os pesos afinados voltam ao genoma e passam para os filhos
uv run train-next-value --run lamarck_s42 --generations 400 --tune-steps 20 --tune-mode lamarckian --set seed=42 --set no_fitness_termination=True
# 4. Divisão de trabalho: lamarckiana com mais mutação de estrutura e menos de pesos
uv run train-next-value --run division_s42 --generations 400 --tune-steps 20 --tune-mode lamarckian --set seed=42 --set no_fitness_termination=True --set conn_add_prob=0.8 --set node_add_prob=0.5 --set activation_mutate_rate=0.3 --set weight_mutate_rate=0.2
```

Para as sementes 1 e 2, troque `42` por `1` e por `2`, na semente e no sufixo do `--run`. O `no_fitness_termination=True` desliga a parada pelo `fitness_threshold` (0,995), que a afinação alcança mais cedo: todos os braços rodam as mesmas 400 gerações.

O NEAT puro roda também pelo mesmo tempo de relógio do braço mais lento, para comparar o que cada método faz com o mesmo tempo de máquina. O tempo gasto por um treino fica gravado nele (em minutos):

```bash
uv run python -c "from function_predictor.neat_core import load_state; from function_predictor.next_value import run_state_path; print(load_state(run_state_path('division_s42')).elapsed_seconds / 60)"
uv run train-next-value --run neat_time_s42 --minutes <minutos do braço mais lento> --set seed=42 --set no_fitness_termination=True
```

No notebook, troque `RUN` em cada braço e compare o MSE de teste, as espécies por geração e o tamanho do genoma.

**2. Analisar no notebook.** O notebook não treina: carrega o estado salvo e faz os gráficos.

```bash
uv run jupyter notebook    # abre o notebooks/next_value.ipynb
```

Rode a célula **Setup** (ela escolhe o treino em `RUN`) e depois qualquer seção, na ordem que quiser.

Verificação do código:

```bash
uv run ruff check .
uv run pyright
```

## Estrutura

```text
config/neat.cfg                  configuração do NEAT (explicada na aula)
docs/NEAT_GUIDE.md               a aula
notebooks/next_value.ipynb       análise de um treino (só carrega, não treina)
src/function_predictor/
  generators/                    as famílias de funções
  datasets.py                    sequências e dataset balanceado por função
  baselines.py                   preditores fixos de comparação
  next_value.py                  dados do experimento e o comando `train-next-value`
  neat_core/
    evaluator.py                 janelas, normalização, MSE e fitness (rede calculada em todas as janelas de uma vez)
    trainer.py                   treino, salvar e retomar o estado a cada geração
    tuner.py                     afinação por gradiente (Adam em PyTorch) dos pesos de cada genoma
    visualizer.py                gráficos de evolução, pesos, erro, extrapolação e topologia
runs/next_value/<run>/state.pkl  estado de cada treino (fora do git)
```

## Roteiro

1. **Janela → próximo valor** (NEAT): atual.
2. **Aproximar f(x):** uma rede por função, com entrada x e saída f(x). Mostra o teorema da aproximação universal na prática: uma rede acerta bem dentro do intervalo em que foi treinada e erra fora dele, porque aprende a forma da curva, não a fórmula.
3. **Descobrir a fórmula** (regressão simbólica, ex.: [PySR](https://github.com/MilesCranmer/PySR)): a busca devolve uma expressão como `3x² + 1`, que resolve os dois anteriores de forma exata, desde que a fórmula real caiba no vocabulário de operações da busca.
