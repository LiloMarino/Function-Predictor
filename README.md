# Function Predictor

Redes neurais evoluídas com NEAT (*NeuroEvolution of Augmenting Topologies*) para prever o próximo valor de sequências geradas por funções matemáticas desconhecidas.

```text
Entrada: [1, 4, 9, 16, 25, 36, 49, 64, 81, 100]
Saída esperada: 121
```

A rede vê só a janela de valores e nunca a fórmula. O NEAT evolui ao mesmo tempo os pesos e a forma da rede (quantos neurônios, quais ligações), começando de redes mínimas. O mesmo comando treina outros métodos (uma rede comum com poda e a busca simbólica) em dois problemas, e cada treino fica salvo para pausar, continuar e analisar no notebook.

## Instalação

Requer [uv](https://docs.astral.sh/uv/).

```bash
uv sync                    # cria o .venv com Python 3.13 e instala o pacote em modo editável (inclui o PyTorch, usado na afinação)
```

## Treinar

`uv run train` sozinho, num terminal, abre o treino guiado: um passo a passo que pergunta o problema, a função, o método, se o treino é novo ou continua um que existe, as opções do método e a duração. No fim mostra o comando equivalente, pergunta "Rodar?" e, depois do treino, lista os próximos passos (abrir o notebook, continuar o treino).

```bash
uv run train
```

`Ctrl+C` pausa, e o mesmo comando continua de onde parou. Todas as opções, a regra de retomada e os protocolos dos experimentos estão em [docs/TRAINING.md](docs/TRAINING.md).

### Problemas e métodos

| Problema (`--problem`) | O que a rede ou a fórmula recebe e prevê |
|---|---|
| `next-value` | Uma janela de 10 valores seguidos de uma sequência; prevê o 11º. |
| `fx` | Um número x; prevê f(x), para uma das 8 funções do projeto (`--function`). |

| Método (`--method`) | O que faz |
|---|---|
| `neat` | Evolui a forma e os pesos da rede, com ou sem afinação dos pesos por gradiente (`--tune-steps`). |
| `mlp` | Rede de camadas fixas treinada com Adam e podada por magnitude (zera os pesos de menor valor). |
| `pysr` | Procura a fórmula em vez de treinar uma rede: no `fx`, a fórmula de f(x); no `next-value`, a regra que dá o próximo valor. |

O primeiro uso do `pysr` baixa o Julia (cerca de 1,3 GB, uma vez só, com internet); os detalhes estão em [docs/TRAINING.md](docs/TRAINING.md#comandos-de-exemplo).

## Notebooks

Cada problema tem o seu notebook, `notebooks/next_value.ipynb` e `notebooks/fx.ipynb`. Eles não treinam: carregam um treino salvo, de qualquer método, e fazem os gráficos.

```bash
uv run jupyter notebook    # abre o notebooks/next_value.ipynb ou o notebooks/fx.ipynb
```

Troque `RUN` na célula **Setup** pelo nome do treino e rode qualquer seção, na ordem que quiser.

## Verificação

```bash
uv run ruff check .
uv run pyright
uv run pytest
```

## Leitura

- [docs/TRAINING.md](docs/TRAINING.md): todas as opções do `train`, a retomada, os comandos e os protocolos de cada experimento e onde está cada coisa no código.
- [docs/NEAT_GUIDE.md](docs/NEAT_GUIDE.md): a aula que explica o NEAT do zero, cada chave do `neat.cfg`, como ler as métricas e por que os polinômios têm uma solução exata que a rede pode redescobrir.
- [ROADMAP.md](ROADMAP.md): o que já foi feito e o que vem a seguir.
