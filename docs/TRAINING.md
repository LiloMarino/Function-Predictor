# Treino: referência do `train`

Tudo o que o comando `train` aceita, o jeito como ele guarda e retoma o estado de um treino e os comandos e protocolos de cada experimento. O [README](../README.md) tem o resumo e o passo a passo guiado; a aula [NEAT_GUIDE.md](NEAT_GUIDE.md) explica o NEAT do zero, cada chave do `neat.cfg` e como ler as métricas.

**Dois jeitos de rodar.** `uv run train` sozinho, num terminal, abre o passo a passo guiado: pergunta problema, função, método, treino novo ou continuar, opções e duração, mostra o comando equivalente e pergunta "Rodar?". Com qualquer argumento, ou fora de um terminal, vale a linha de comando, descrita abaixo. Em cada experimento, o texto diz qual caminho do passo a passo chega a ele; o que depende de `--set`, `--seed`, `--patience` ou `--tune-mode` só existe na linha de comando.

## Comandos de exemplo

Um comando só treina qualquer método em qualquer problema: `--problem` escolhe o problema, `--method` o método e `--run` o nome do treino (padrão `main`). O console mostra o andamento.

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

## Estado e retomada

O estado inteiro é salvo a cada passo em `runs/<problema>/<run>/state.pkl` (o próximo valor usa `runs/next_value/`, o f(x) usa `runs/fx/`): a cada geração no NEAT, a cada época na MLP e a cada bloco de 10 iterações no PySR. `Ctrl+C` pausa, e rodar o mesmo comando de novo continua do último passo completo, inclusive depois de desligar o PC. Pausar e continuar dá exatamente o mesmo treino que rodar direto (no PySR, no modo padrão, que é o determinístico). O método fica gravado no treino: continuar com outro `--method` para com erro.

No passo a passo, a pergunta "Treino novo ou continuar um que existe?" lista os treinos do problema e do método escolhidos, com o ponto onde cada um parou, e o resumo mostra o comando equivalente.

## Opções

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
| `--workers N` | NEAT: quantos processos afinam os genomas em paralelo (padrão: metade das threads da máquina, um por núcleo físico; `1` afina no processo principal). Não muda o resultado e não fica gravado no treino. Com várias sementes rodando lado a lado, divida os núcleos entre elas, por exemplo `--workers 4` em três terminais. |
| `--set chave=valor` | NEAT: sobrepõe uma chave do `config/neat.cfg` e do preset, sem mexer nos arquivos, pelo nome da chave. Repetível. |
| `--preset explore\|refine` | NEAT: usa a configuração pronta de `config/presets/<nome>.cfg` (só as chaves que diferem do cfg base) por cima do `config/neat.cfg`. |
| `--new-phase` | NEAT: ao continuar um treino, abre uma fase nova na geração atual, só com o `--preset`, o `--set` e a afinação pedidos. Sem ela, continuar com valores diferentes dos gravados na fase para com erro. Receita "explorar e depois refinar" na [seção 8.5](NEAT_GUIDE.md#85-presets-e-fases-configurações-prontas-e-a-troca-no-meio-do-treino) e [mais abaixo](#experimento-presets-e-fases-explorar-e-depois-refinar). |
| `--hidden 50,50,50` | MLP: tamanhos das camadas ocultas. |
| `--prune` / `--no-prune` | MLP: com poda (o padrão) ou só a rede cheia. |
| `--iterations N` | PySR: roda mais N iterações nesta sessão e para (padrão 100, o padrão do PySR). |
| `--parallel` | PySR: usa todos os núcleos. Fica mais rápido e perde a reprodutibilidade: o mesmo comando dá fórmulas diferentes. O padrão é um núcleo e determinístico (a mesma semente dá a mesma fórmula). O modo fica gravado no treino: continuar no outro modo para com erro. |

Uma opção de outro método ou de outro problema para com erro (`--tune-steps` com `--method mlp`, `--function` com `--problem next-value`, por exemplo). As opções do método ficam gravadas no treino: continuar sem passá-las usa as gravadas, e continuar com valores diferentes para com erro e mostra os dois. A aula explica a afinação ([seção 8](NEAT_GUIDE.md#8-afinação-por-gradiente-neat--adam)).

## Os métodos

**NEAT.** Evolui ao mesmo tempo os pesos e a forma da rede (quantos neurônios, quais ligações), começando de redes mínimas. Com `--tune-steps`, cada rede ganha antes alguns passos de gradiente nos pesos. A aula [NEAT_GUIDE.md](NEAT_GUIDE.md) tem o detalhe.

**A MLP com poda.** Treina uma rede tanh com Adam, parando quando o erro de validação (40 das 200 sequências, separadas inteiras) deixa de melhorar por 20 épocas. Depois zera 20% dos pesos vivos de menor valor absoluto, retreina com eles zerados e repete, até o erro de validação passar de 1,10 vezes o da rede cheia. A rede escolhida é a última antes disso. É a régua de rede podada do benchmark, agora como método com pausa e retomada.

**A busca simbólica (PySR).** Em vez de treinar uma rede, evolui fórmulas: árvores de operações sobre as entradas e constantes, com `+ − × ÷ ^` e `sin cos exp log sqrt abs`. A cada tamanho de fórmula guarda a de menor erro (o hall da fama), e o modelo é a equação que o PySR escolhe dele (a que mais reduz o erro por tamanho a mais). Uma iteração é um ciclo de evolução das populações; o padrão de 100 iterações é o do PySR, e o treino anda em blocos de 10, salvando o estado (o regressor com as populações do Julia) depois de cada bloco. Os arquivos do PySR (hall da fama em CSV e cópias de segurança) ficam na pasta do treino, ao lado do `state.pkl`.

## Os dois problemas

### Próximo valor: janela → próximo valor

- **Janela:** 10 valores consecutivos (`WINDOW_SIZE` em `problems/next_value/windows.py`), normalizados pela média e pelo desvio-padrão da própria janela (o desvio-padrão mede o quanto os 10 valores variam em torno da média deles).
- **Alvo:** o 11º valor, na mesma escala.
- **Nota da rede (fitness):** 1 / (1 + MSE), em que MSE é o erro quadrático médio das previsões: a média de (previsto − real)², medida na escala da janela. Menor é melhor: MSE 0,01 é um erro típico de 0,1 desvio-padrão (bom) e MSE 0,4 é de 0,63 desvio (ruim). O fitness vai de 0 (péssimo) a 1 (perfeito): MSE 0,01 dá 0,990 e MSE 0,4 dá 0,714.
- **Régua:** três preditores fixos (repetir o último valor, seguir a reta dos dois últimos, filtro de diferenças finitas de grau 4). A rede só aprendeu algo útil se bater esses três.

Famílias de funções, com parâmetros sorteados a cada sequência:

| Família | Funções |
|---|---|
| Polinomial | linear, quadrática, cúbica, quártica |
| Exponencial | a·e^(b·x) + c |
| Logarítmica | a·ln(b·x + c) + d |
| Trigonométrica | seno, cosseno |

A aula [NEAT_GUIDE.md](NEAT_GUIDE.md) explica por que os polinômios têm uma solução exata que a rede pode redescobrir.

### Aproximar f(x)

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

No passo a passo: fx → uma função (ou "Todas as 8, uma depois da outra") → método.

## Experimento: afinação por gradiente (próximo valor, 4 braços)

Compara quatro jeitos de combinar o NEAT com o Adam, que é o método que ajusta cada peso pelo gradiente (a direção em que o erro cai); a [seção 8](NEAT_GUIDE.md#8-afinação-por-gradiente-neat--adam) da aula explica a afinação. População 300 (o `pop_size` do cfg) e 20 passos de Adam, 400 gerações por braço, em 3 sementes. Cada braço roda no seu `--run`, e dá para rodar vários ao mesmo tempo, um por núcleo. Comandos para a semente 42:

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

**No passo a passo.** O NEAT puro e a lamarckiana (a afinação padrão) chegam pelo caminho: próximo valor → neat → treino novo → preset "nenhum" → "Não, NEAT puro" (braço 1) ou "Sim, 20 passos por genoma" (braço 3) → "Um número de gerações": 400. A semente padrão do NEAT já é 42. O protocolo, porém, desliga a parada pelo `fitness_threshold` com `--set`, e o baldwiniano pede `--tune-mode`; os dois só existem na linha de comando, então os comandos acima valem para reproduzir o experimento. O passo a passo serve para um treino exploratório com a mesma ideia.

**Atalho para a divisão de trabalho.** A mesma ideia (mais mutação de estrutura, menos de pesos, com a afinação cuidando dos pesos) agora tem uma configuração pronta, o preset `explore`:

```bash
uv run train --problem next-value --method neat --run division_explore --generations 400 --preset explore --tune-steps 20
```

No passo a passo: próximo valor → neat → treino novo → preset `explore` → "Sim, 20 passos por genoma" → 400 gerações. O preset muda outras chaves além das quatro do braço 4 (a população vai a 1000, por exemplo; a tabela está na [seção 8.5](NEAT_GUIDE.md#85-presets-e-fases-configurações-prontas-e-a-troca-no-meio-do-treino) da aula), então o comando com `--set` é o que reproduz o experimento registrado.

**Mesmo tempo de relógio.** O NEAT puro roda também pelo mesmo tempo de relógio do braço mais lento, para comparar o que cada método faz com o mesmo tempo de máquina. O tempo gasto por um treino fica gravado nele (em minutos):

```bash
uv run python -c "from function_predictor.neat_core import load_state; print(load_state('runs/next_value/division_s42/state.pkl').elapsed_seconds / 60)"
uv run train --problem next-value --method neat --run neat_time_s42 --minutes <minutos do braço mais lento> --seed 42 --set no_fitness_termination=True
```

No passo a passo, a duração "Um número de minutos de relógio" faz o mesmo que `--minutes`; a semente e o `--set` ficam só na linha de comando.

No notebook, troque `RUN` em cada braço e compare o MSE de teste, as espécies por geração e o tamanho do genoma.

## Experimento: aproximar f(x), 8 funções × 3 braços

População 300 (o `pop_size` do cfg), 400 gerações nos braços do NEAT e semente 42. Os três braços de cada função são NEAT puro, NEAT com 20 passos de Adam por genoma e MLP com poda; o nome do treino diz função e braço (`sine_neat`, `sine_adam`, `sine_mlp`). Num PowerShell, na raiz do projeto:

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

**No passo a passo.** Os três braços chegam por: fx → "Todas as 8, uma depois da outra" → método, uma vez por braço:

- NEAT puro: neat → "Não, NEAT puro" → "Um número de gerações": 400.
- NEAT com Adam: neat → "Sim, 20 passos por genoma" → 400 gerações.
- MLP: mlp → "Sim, treina e depois poda por magnitude" → "Até terminar".

O passo a passo roda as 8 funções em sequência, com a semente padrão (42) e os treinos nomeados `<função>_<método>`: os dois braços do NEAT usam o mesmo nome (`sine_neat`), então o segundo braço continua o primeiro em vez de abrir um treino `sine_adam`. Para manter os dois lado a lado, e para desligar a parada pelo `fitness_threshold`, valem os comandos acima.

**Critério.** Para cada função e cada método, o MSE dentro e fora do treino contra o MSE dentro e fora da régua do polinômio. No `notebooks/fx.ipynb`, troque `RUN` por cada treino (`sine_neat`, `sine_adam`, `sine_mlp`, …) e leia a seção 3, que traz o MSE de treino, dentro e fora do modelo e da régua, com o número de pontos de cada conjunto. Para o PySR, some também o veredito da seção 4 nas 8 funções (`<função>_pysr`) e compare o MSE dentro e fora dele com o dos outros métodos e o da régua do polinômio. O veredito está descrito em [Achou a fórmula?](#achou-a-fórmula).

## Experimento: busca simbólica (PySR)

O PySR procura a fórmula em vez de treinar uma rede: no f(x), a fórmula de f(x); no próximo valor, a regra que dá o próximo valor.

**Protocolo.** Uma busca por função, semente 42, modo determinístico (o padrão), 100 iterações (o padrão do PySR). O nome do treino é `<função>_pysr`.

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

**No passo a passo.** Os dois protocolos chegam por inteiro: fx → "Todas as 8, uma depois da outra" → pysr → "Não, um núcleo e determinístico" → "Um número de iterações" (100) ou "O padrão (100 iterações)"; no próximo valor: próximo valor → pysr → treino novo (nome `pysr`) → as mesmas respostas. A semente padrão do PySR já é 42, e o nome do treino padrão é `<função>_pysr`.

### Achou a fórmula?

Em qualquer método do f(x), o treino achou a fórmula quando o modelo acerta a função real de x = 0 a x = 120 (três vezes o intervalo de treino), em 2.401 pontos, com erro máximo menor que 0,01 (1% do desvio-padrão do y de treino). O critério olha os valores, não a forma da expressão, e um valor infinito ou NaN conta como não achou. A seção 4 do `notebooks/fx.ipynb` dá o veredito, o erro máximo e o gráfico até 120, e a seção 5 traz, num treino PySR, a fórmula real ao lado da achada e o hall da fama. O resultado do protocolo é a contagem "em N de 8 funções o PySR achou a fórmula".

## Experimento: presets e fases (explorar e depois refinar)

Um preset é uma configuração pronta do NEAT em `config/presets/<nome>.cfg`; uma fase é um trecho do treino com um preset, um `--set` e uma afinação gravados. A [seção 8.5](NEAT_GUIDE.md#85-presets-e-fases-configurações-prontas-e-a-troca-no-meio-do-treino) da aula explica os dois presets chave por chave, o que é uma fase e o que acontece ao continuar. A receita é explorar primeiro, com `explore`, e lapidar depois, com `refine` e a afinação por gradiente:

```bash
uv run train --problem next-value --method neat --run divisao --preset explore --generations 300
uv run train --problem next-value --method neat --run divisao --preset refine --tune-steps 20 --new-phase --generations 600
```

`--generations` conta as gerações de cada comando, não o total do treino: o primeiro roda 300 gerações e o segundo abre a fase `refine` na geração 300 e roda mais 600.

**No passo a passo.** Os dois comandos chegam por inteiro, no mesmo treino:

1. próximo valor → neat → treino novo (nome `divisao`) → preset `explore` → "Não, NEAT puro" → "Um número de gerações": 300.
2. próximo valor → neat → "Continuar 'divisao'" → "Abrir uma fase nova" → preset `refine` → "Sim, 20 passos por genoma" → 600 gerações.

Sem a opção "Abrir uma fase nova", o passo a passo continua a fase atual, como o mesmo comando de novo. O `--set` e o `--tune-mode` só existem na linha de comando.

## Onde está cada coisa no código

```text
config/neat.cfg                  configuração do NEAT (vale para qualquer problema); config/presets/ guarda os presets
benchmarks/                      régua da rede podada (dense_prune.py) e comparação de motores do NEAT
notebooks/                       análise de um treino de qualquer método (só carrega, não treina)
src/function_predictor/
  generators/                    as famílias de funções, escritas como fórmulas SymPy (a função numpy sai da fórmula)
  datasets.py                    sequências e dataset balanceado por função
  problem.py                     o conjunto de dados (entradas, alvos, grupos) e o contrato de um problema
  model.py                       o contrato de um modelo treinado (`predict`) e as réguas como fórmulas
  run_state.py                   gravar e ler o estado de um treino, e o caminho em `runs/`
  train.py                       o comando `train`
  interactive.py                 o passo a passo guiado, que monta as linhas de comando do `train`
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
tests/                           testes do passo a passo guiado (pytest)
```
