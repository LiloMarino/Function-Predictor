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
uv sync                    # cria o .venv com Python 3.13 e instala o pacote em modo editável
```

**1. Treinar no terminal.** O console mostra cada geração: fitness, espécies e tempo.

```bash
uv run train-next-value                   # treina até o Ctrl+C ou até o fitness_threshold do cfg
uv run train-next-value --generations 100 # roda mais 100 gerações e para
uv run train-next-value --patience 100    # para sozinho depois de 100 gerações sem melhorar
uv run train-next-value --run trig        # outro treino, em outra pasta
```

O estado inteiro (população, espécies, sorteios, histórico e melhor genoma) é salvo a cada geração em `runs/next_value/<run>/state.pkl`. `Ctrl+C` pausa, e rodar o mesmo comando de novo continua da última geração completa, inclusive depois de desligar o PC. Pausar e continuar dá exatamente o mesmo treino que rodar direto.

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
    visualizer.py                gráficos de evolução, pesos, erro, extrapolação e topologia
runs/next_value/<run>/state.pkl  estado de cada treino (fora do git)
```

## Roteiro

1. **Janela → próximo valor** (NEAT): atual.
2. **Aproximar f(x):** uma rede por função, com entrada x e saída f(x). Mostra o teorema da aproximação universal na prática: uma rede acerta bem dentro do intervalo em que foi treinada e erra fora dele, porque aprende a forma da curva, não a fórmula.
3. **Descobrir a fórmula** (regressão simbólica, ex.: [PySR](https://github.com/MilesCranmer/PySR)): a busca devolve uma expressão como `3x² + 1`, que resolve os dois anteriores de forma exata, desde que a fórmula real caiba no vocabulário de operações da busca.
