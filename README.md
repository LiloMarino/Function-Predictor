# Function Predictor (NEAT)

Redes neurais evoluídas com NEAT (*NeuroEvolution of Augmenting Topologies*) para prever o próximo valor de sequências geradas por funções matemáticas desconhecidas.

```text
Entrada: [1, 4, 9, 16, 25, 36, 49, 64, 81, 100]
Saída esperada: 121
```

A rede vê só a janela de valores e nunca a fórmula. O NEAT evolui ao mesmo tempo os pesos e a forma da rede (quantos neurônios, quais ligações), começando de redes mínimas.

## Experimento atual: janela → próximo valor (A)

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
uv run jupyter notebook    # abre o notebooks/a_next_value.ipynb
```

Verificação do código:

```bash
uv run ruff check .
uv run pyright
```

## Estrutura

```text
config/neat.cfg                  configuração do NEAT (explicada na aula)
docs/NEAT_GUIDE.md               a aula
notebooks/a_next_value.ipynb     experimento A: dados, linhas de base, treino, teste, topologia
src/function_predictor/
  generators/                    as famílias de funções
  datasets.py                    sequências e dataset balanceado por função
  baselines.py                   preditores fixos de comparação
  neat_core/
    evaluator.py                 janelas, normalização, MSE e fitness
    trainer.py                   treino paralelo, checkpoints, salvar/carregar genoma
    visualizer.py                gráficos de treino, previsão, extrapolação e topologia
runs/                            checkpoints e modelos salvos (fora do git)
```

## Roteiro

1. **A. Janela → próximo valor** (NEAT): atual.
2. **B. Aproximar f(x):** uma rede por função, com entrada x e saída f(x). Mostra o teorema da aproximação universal na prática: uma rede acerta bem dentro do intervalo em que foi treinada e erra fora dele, porque aprende a forma da curva, não a fórmula.
3. **C. Descobrir a fórmula** (regressão simbólica, ex.: [PySR](https://github.com/MilesCranmer/PySR)): a busca devolve uma expressão como `3x² + 1`, que resolve A e B de forma exata, desde que a fórmula real caiba no vocabulário de operações da busca.
