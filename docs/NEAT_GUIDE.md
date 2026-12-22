# Aula: NEAT aplicado ao Function Predictor

Esta aula explica o NEAT a partir do zero e usa o `config/neat.cfg` deste projeto como fio condutor. Cada chave do arquivo aparece aqui com quatro respostas: o que ela faz, o que faz neste experimento, por que o valor atual foi escolhido e o que acontece se ele subir ou descer.

1. [O problema em uma página](#1-o-problema-em-uma-página)
2. [NEAT do zero](#2-neat-do-zero)
3. [O `neat.cfg` chave por chave](#3-o-neatcfg-chave-por-chave)
4. [Métricas: como ler cada número](#4-métricas-como-ler-cada-número)
5. [A recorrência exata: o que a rede pode descobrir](#5-a-recorrência-exata-o-que-a-rede-pode-descobrir)
6. [Diagnóstico pelo console e pelos gráficos](#6-diagnóstico-pelo-console-e-pelos-gráficos)
7. [Receitas de experimento](#7-receitas-de-experimento)
8. [Afinação por gradiente: NEAT + Adam](#8-afinação-por-gradiente-neat--adam)

---

## 1. O problema em uma página

Uma função escondida gera uma sequência com x = 0, 1, 2, …, 39. A rede vê 10 valores seguidos (a **janela**) e precisa dizer qual é o 11º.

```text
sequência: 3.0  4.1  5.9  8.2  11.0  14.3  18.1  22.4  27.2  32.5 | ?
           └──────────────────── janela (10) ───────────────────┘   └ alvo
```

Antes de entrar na rede, a janela é **normalizada**: cada valor vira "quantos desvios-padrão ele está acima ou abaixo da média da janela" (o desvio-padrão está explicado na [seção 4](#4-métricas-como-ler-cada-número)). O alvo vai para a mesma escala, calculada **só com os 10 valores da janela**. Assim a rede nunca vê o valor que precisa prever, e uma sequência que vai de 1000 a 1010 fica com a mesma cara de uma que vai de 0 a 10.

```mermaid
flowchart LR
    S["Sequência<br/>40 valores"] --> J["Janela<br/>10 valores"]
    J --> N["Normaliza<br/>média 0, desvio 1"]
    N --> R["Rede NEAT"]
    R --> P["Previsão<br/>escala normalizada"]
    P --> D["Desfaz a normalização<br/>× desvio + média"]
    D --> Y["Próximo valor previsto"]
```

Cada sequência de 40 pontos gera 30 janelas: a primeira prevê o ponto 10, a última prevê o ponto 39. O treino usa 8 funções × 25 sequências × 30 janelas = **6.000 previsões por genoma**, e a nota do genoma é o erro médio nessas 6.000.

As famílias e as faixas de parâmetro sorteadas ficam em `src/function_predictor/datasets.py` (`DEFAULT_PARAM_RANGES`):

| Família | Fórmula | Funções |
|---|---|---|
| polinomial | a·x + b, até a·x⁴ + b·x³ + c·x² + d·x + e | linear, quadrática, cúbica, quártica |
| exponencial | a·e^(b·x) + c | exponential |
| logarítmica | a·ln(b·x + c) + d | logarithmic |
| trigonométrica | a·sen(b·x + c) + d, a·cos(b·x + c) + d | sine, cosine |

---

## 2. NEAT do zero

### 2.1 A ideia

Uma rede neural comum tem a forma fixa (quantas camadas, quantos neurônios), e o treino só ajusta os pesos. O NEAT (*NeuroEvolution of Augmenting Topologies*) evolui **os pesos e a forma ao mesmo tempo**, como numa seleção natural:

- Cada indivíduo da população é um **genoma**: a receita de uma rede.
- Os melhores têm mais filhos. Filhos herdam pedaços dos pais (**crossover**) e sofrem pequenas mudanças aleatórias (**mutações**).
- As redes **começam mínimas** e crescem só quando crescer ajuda. Daí o "Augmenting Topologies" do nome.

Não há gradiente nem backpropagation: a única informação que o NEAT usa é a nota final (o **fitness**) de cada rede.

### 2.2 O genoma

O genoma é uma lista de **nós** e uma lista de **conexões**. Cada conexão tem um peso, pode estar habilitada ou desabilitada e carrega um **número de inovação**, uma etiqueta que diz "esta conexão surgiu pela primeira vez na geração tal, ligando o nó A ao nó B". Duas redes que têm a conexão com a mesma etiqueta herdaram essa conexão de um ancestral comum.

```mermaid
flowchart LR
    subgraph G["Genoma"]
        direction TB
        GN["Nós<br/>-1, -2, -3 entradas<br/>0 saída: identity, bias 0.2<br/>5 oculto: tanh, bias -0.4"]
        GC["Conexões<br/>-1→0 peso 0.8<br/>-2→0 peso -1.1 desabilitada<br/>-2→5 peso 0.5<br/>5→0 peso 1.7<br/>-3→0 peso 0.3"]
    end
    G == vira ==> R
    subgraph R["Rede"]
        direction LR
        I1(("-1")) -->|0.8| O(("0"))
        I2(("-2")) -->|0.5| H(("5"))
        H -->|1.7| O
        I3(("-3")) -->|0.3| O
    end
```

Cada nó calcula `saída = ativação(bias + response × agregação(entrada₁ × peso₁, entrada₂ × peso₂, …))`. Na configuração atual a agregação padrão é a soma e o response fica fixo em 1, então a conta vira `ativação(bias + Σ entrada × peso)`.

Neste projeto as entradas têm chaves −1 a −10 (−1 é o valor mais antigo da janela, −10 o mais recente) e a saída tem chave 0. Nós ocultos ganham chaves 1, 2, 3… conforme nascem.

### 2.3 As mutações

| Mutação | O que faz | Chave no cfg |
|---|---|---|
| Ajustar peso | soma um ruído pequeno ao peso | `weight_mutate_rate`, `weight_mutate_power` |
| Trocar peso | sorteia um peso novo do zero | `weight_replace_rate` |
| Ajustar ou trocar bias | idem, no bias de cada nó | `bias_*` |
| Trocar ativação | o nó passa a usar outra função (ex.: `identity` → `sin`) | `activation_mutate_rate` |
| Adicionar conexão | liga dois nós ainda desconectados | `conn_add_prob` |
| Remover conexão | apaga uma conexão | `conn_delete_prob` |
| Adicionar nó | parte uma conexão A→B em duas, A→novo→B, e desabilita a original | `node_add_prob` |
| Remover nó | apaga um nó oculto e suas conexões | `node_delete_prob` |

As quatro primeiras mexem nos números (**mutações paramétricas**). As outras quatro mexem na forma da rede (**mutações estruturais**).

### 2.4 Crossover

Dois pais geram um filho. As conexões com o mesmo número de inovação nos dois pais são **homólogas**, e o filho herda cada uma de um dos pais, ao acaso. As que só um dos pais tem (genes **disjuntos**) vêm do pai com fitness maior. É o número de inovação que permite alinhar duas redes de formas diferentes sem confusão.

### 2.5 Especiação: proteger o que ainda é novo

Uma rede que acabou de ganhar um nó oculto quase sempre fica **pior** no começo: o nó novo nasce com pesos aleatórios. Se ela competir de igual para igual com redes já afinadas, morre antes de ter chance de melhorar.

O NEAT resolve isso dividindo a população em **espécies**. Duas redes são da mesma espécie quando a **distância genética** entre elas (quanto as listas de genes diferem, ver [seção 4.4](#44-distância-genética)) fica abaixo do `compatibility_threshold`. Cada espécie recebe uma cota de filhos proporcional ao fitness **médio** dos seus membros (**fitness compartilhado**), e os membros só competem dentro da própria espécie. Uma ideia nova ganha um nicho e algumas gerações para amadurecer.

### 2.6 O ciclo de uma geração

```mermaid
flowchart TD
    A["População<br/>300 genomas"] --> B["Avalia cada genoma<br/>fitness = 1 / (1 + MSE)"]
    B --> C{"Algum genoma passou<br/>do fitness_threshold?"}
    C -- sim --> Z["Fim: devolve o melhor"]
    C -- não --> D["Agrupa em espécies<br/>distância < compatibility_threshold"]
    D --> E["Remove espécies estagnadas<br/>max_stagnation, species_elitism"]
    E --> F["Divide os 300 filhos entre as espécies<br/>proporcional ao fitness médio"]
    F --> G["Em cada espécie: copia os melhores<br/>elitism"]
    G --> H["Sorteia pais entre os melhores<br/>survival_threshold"]
    H --> I["Crossover + mutações"]
    I --> A
```

---

## 3. O `neat.cfg` chave por chave

O arquivo tem cinco seções. As tabelas abaixo seguem a ordem do arquivo.

### 3.1 `[NEAT]`: o laço principal

| Chave | Valor | O que faz | Por que este valor | Se subir / descer |
|---|---|---|---|---|
| `fitness_criterion` | `max` | Como resumir o fitness da população para comparar com o limite: `max` (melhor indivíduo), `mean` (média) ou `min` (pior). | Interessa só a melhor rede. | `mean` exige que a população inteira seja boa, e o treino quase nunca para antes do fim. |
| `fitness_threshold` | `0.995` | O treino para quando o critério passa deste valor. | 0,995 equivale a MSE 0,005, erro típico de 0,07 desvio. A melhor linha de base chega a 0,974 ([seção 4.6](#46-linhas-de-base-a-régua)), então só para cedo uma rede bem melhor que ela. | Valor mais baixo para o treino mais cedo, com uma rede pior. Acima de 1 o treino nunca para pelo fitness. |
| `pop_size` | `300` | Quantos genomas por geração. | O dobro do valor anterior (200), para caberem 5 a 9 espécies com tamanho útil. Cada geração leva cerca de 0,1 s num núcleo só; com 1.000 genomas, cerca de 0,3 s. | Mais indivíduos exploram mais, mas cada geração custa proporcionalmente mais. |
| `reset_on_extinction` | `False` | Se todas as espécies forem eliminadas por estagnação, cria uma população aleatória nova (`True`) ou interrompe com erro (`False`). | Uma extinção total aqui é sinal de config errada, e o erro deixa isso visível. | `True` esconde o problema e recomeça do zero. |
| `no_fitness_termination` | `False` | `True` ignora o `fitness_threshold` e roda sempre o número de gerações pedido. | O limite de 0,995 já é alto o bastante para não parar por acaso. | `True` serve para comparar configs com o mesmo número de gerações. |
| `seed` | `42` | Semente dos sorteios do NEAT (novidade do neat-python 2.0). | Rodar duas vezes com o mesmo cfg dá o mesmo resultado, então uma mudança no cfg é a única explicação para uma diferença no resultado. | Outra semente gera outra evolução. Para saber se uma melhora é real, rode com 3 sementes diferentes. |

### 3.2 `[DefaultGenome]`: estrutura inicial

| Chave | Valor | O que faz | Por que este valor |
|---|---|---|---|
| `num_inputs` | `10` | Neurônios de entrada, ou seja, o **tamanho da janela**. No treino, o número de entradas vem do problema (`WINDOW_SIZE` em `problems/next_value/windows.py`) e sobrepõe este valor; o do cfg é só o padrão. Para mudar a janela, mude `WINDOW_SIZE`. | 10 valores bastam para a recorrência dos polinômios (5 valores) e da senoide (4 valores), com folga. |
| `num_outputs` | `1` | Neurônios de saída. | Uma previsão: o próximo valor. |
| `num_hidden` | `0` | Neurônios ocultos na geração 0. | O NEAT começa mínimo e cresce se precisar. A solução exata para os polinômios não usa nenhum oculto ([seção 5](#5-a-recorrência-exata-o-que-a-rede-pode-descobrir)). |
| `feed_forward` | `True` | Proíbe ciclos: o sinal só anda da entrada para a saída. | A janela já carrega toda a memória necessária. Ciclos (redes recorrentes) seriam úteis se a rede visse um valor por vez. |
| `initial_connection` | `full_direct` | Como os genomas nascem conectados. `full_direct` liga cada entrada direto à saída. Outras opções: `unconnected` (sem conexão nenhuma), `fs_neat_nohidden` (uma entrada sorteada ligada à saída), `partial_direct 0.5` (cada conexão existe com 50% de chance). | As 10 entradas começam ligadas à saída com pesos aleatórios, e a evolução decide quais manter. Com `fs_neat_nohidden`, todas as redes nasceriam usando 1 valor só, e cada valor extra precisaria ser descoberto por mutação. |

### 3.3 `[DefaultGenome]`: ativação e agregação

**Ativação** é a função que o nó aplica ao final da conta. As opções deste projeto:

| Nome | Fórmula | Saída possível | Para que serve aqui |
|---|---|---|---|
| `identity` | f(z) = z | qualquer número | Somas ponderadas puras, que é o formato das recorrências exatas. |
| `tanh` | tangente hiperbólica | entre −1 e +1 | Curvas suaves e saturação. |
| `sin` | sen(z) | entre −1 e +1 | Padrões periódicos. |
| `gauss` | e^(−z²) | entre 0 e 1 | Respostas "em sino", úteis para detectar uma faixa de valores. |
| `relu` | máx(0, z) | 0 ou positivo | Comportamento por partes. |

| Chave | Valor | O que faz | Por que este valor |
|---|---|---|---|
| `activation_default` | `identity` | Ativação com que todo nó nasce, **inclusive o nó de saída**. No neat-python, saída e ocultos dividem as mesmas chaves de ativação. | A saída precisa alcançar qualquer valor. Exemplo: numa janela 0, 1, …, 9 normalizada, o último valor vira +1,57 e o próximo (10) vira +1,91. `tanh` não passa de 1, então nunca acertaria. |
| `activation_mutate_rate` | `0.1` | Chance de cada nó trocar de ativação a cada geração, sorteando entre `activation_options`. | Baixa, para a saída ficar quase sempre em `identity` e os ocultos ainda poderem experimentar. Vale conferir a ativação da saída da rede vencedora (seção 4 do notebook). |
| `activation_options` | `identity tanh sin gauss relu` | Cardápio de ativações para as mutações. | `sin` combina com as senoides, `tanh`/`gauss`/`relu` dão curvatura. |
| `aggregation_default` | `sum` | Como o nó junta as entradas: somando (`sum`), multiplicando (`product`), pelo máximo (`max`), etc. | A soma é o padrão das redes neurais. |
| `aggregation_mutate_rate` | `0.05` | Chance de um nó trocar a agregação. | Baixa: `product` é poderoso mas instável. |
| `aggregation_options` | `sum product` | Cardápio de agregações. | `product` deixa a rede **multiplicar** sinais. A recorrência da senoide e da exponencial tem pesos que dependem da frequência ou da taxa de crescimento ([seção 5](#5-a-recorrência-exata-o-que-a-rede-pode-descobrir)), e para usar esses pesos a rede precisa multiplicar uma estimativa por um valor da janela. |

### 3.4 `[DefaultGenome]`: bias, response e pesos

As três famílias de chaves funcionam igual. Usando o peso como exemplo:

| Chave | Valor | O que faz |
|---|---|---|
| `weight_init_type` | `gaussian` | Os pesos nascem sorteados de uma curva normal (`gaussian`) ou de uma faixa uniforme (`uniform`). |
| `weight_init_mean` | `0.0` | Centro do sorteio inicial. |
| `weight_init_stdev` | `1.0` | Espalhamento do sorteio inicial. Com média 0 e desvio 1, cerca de 95% dos pesos nascem entre −2 e +2. |
| `weight_min_value` / `weight_max_value` | `-30` / `30` | Teto e piso do peso. |
| `weight_mutate_rate` | `0.8` | Chance de cada peso levar um empurrão a cada geração. |
| `weight_mutate_power` | `0.5` | Tamanho típico do empurrão: o ruído somado tem desvio 0,5. |
| `weight_replace_rate` | `0.1` | Chance de o peso ser jogado fora e sorteado de novo. |

Os valores de peso e bias vêm do exemplo padrão do neat-python e funcionaram bem nas calibrações. O teto de 30 sobra: a recorrência dos polinômios usa pesos até 10.

| Grupo | Valores | Por quê |
|---|---|---|
| `bias_*` | mesma forma dos pesos, com `mutate_rate 0.7` | O bias desloca a saída de cada nó. Depois da normalização, o alvo médio fica perto de 0, então o bias ideal da saída também fica perto de 0. |
| `response_*` | média 1, desvio 0, todas as taxas de mutação 0 | O response multiplica a soma antes da ativação. Ele duplica o papel dos pesos (multiplicar todos os pesos de um nó por 2 dá o mesmo efeito), então fica fixo em 1 e o espaço de busca encolhe. |

**Se subir ou descer:** `mutate_power` grande dá saltos largos (bom para escapar de soluções ruins, ruim para afinar). `mutate_rate` alto mexe em quase tudo a cada geração. `replace_rate` alto joga fora o que já foi aprendido.

### 3.5 `[DefaultGenome]`: distância genética e mutação estrutural

| Chave | Valor | O que faz | Por que este valor |
|---|---|---|---|
| `compatibility_disjoint_coefficient` | `1.0` | Peso dos genes que só uma das redes tem no cálculo da distância genética ([seção 4.4](#44-distância-genética)). | Padrão do NEAT. |
| `compatibility_weight_coefficient` | `0.5` | Peso das diferenças de valor (peso, bias, ativação) entre genes que as duas redes têm. | Padrão do NEAT: uma diferença de forma pesa mais que uma diferença de número. |
| `conn_add_prob` | `0.5` | Chance de um genoma ganhar uma conexão a cada geração. | Metade dos filhos tenta uma ligação nova. |
| `conn_delete_prob` | `0.2` | Chance de perder uma conexão. | Menor que a de adicionar, para a rede poder crescer. Com as duas em 0,5 (valor anterior), as redes encolhiam até 2 conexões. |
| `node_add_prob` | `0.2` | Chance de ganhar um nó oculto. | Crescimento moderado. |
| `node_delete_prob` | `0.1` | Chance de perder um nó oculto. | Metade da chance de ganhar. |
| `single_structural_mutation` | `False` | `True` permite no máximo uma mutação estrutural por genoma por geração. | Com `False`, um filho pode ganhar um nó e uma conexão de uma vez. |
| `structural_mutation_surer` | `default` | Com `True`, uma tentativa de adicionar uma conexão que já existe reabilita essa conexão, e uma tentativa de adicionar nó numa rede sem conexões adiciona uma conexão. `default` copia o valor de `single_structural_mutation`. | Segue `single_structural_mutation` (ou seja, `False`). |
| `enabled_default` | `True` | Conexões nascem habilitadas. | — |
| `enabled_mutate_rate` | `0.01` | Chance de uma conexão alternar entre habilitada e desabilitada. | Baixa: liga e desliga caminhos sem apagar o peso. |
| `enabled_rate_to_false_add` / `enabled_rate_to_true_add` | `0.0` | Ajustes extras nessa chance, só no sentido "desabilitar" ou "reabilitar". | Desligados. |

### 3.6 `[DefaultSpeciesSet]`

| Chave | Valor | O que faz |
|---|---|---|
| `compatibility_threshold` | `2.4` | Distância genética máxima para duas redes caberem na mesma espécie. |

A seção guarda o nome da classe do neat-python, mas quem separa as espécies é o `FastSpeciesSet` (`neat_core/species.py`): o mesmo algoritmo, com as distâncias de cada representante contra a população inteira calculadas de uma vez pelo numpy, e as mesmas espécies bit a bit. Com 10.000 indivíduos e 338 espécies, a geração caiu de uns 60 s para uns 4 s; sem isso, a especiação dominava o tempo das populações grandes, porque compara cada representante com cada genoma.

Esta é a chave mais sensível do arquivo. O alvo é **5 a 15 espécies** durante a maior parte do treino. Com 1 espécie, nada protege as inovações. Com 30 espécies em 300 indivíduos, cada uma fica com cerca de 10 membros e quase nenhuma evolui.

O valor 2,4 saiu de três treinos de calibração, todos com 300 indivíduos e semente 42:

| Threshold | Gerações | Espécies | Melhor fitness | Rede vencedora | Tempo por geração |
|---|---|---|---|---|---|
| 2,0 | 30 | subiu de 2 para 30 | 0,895 | — | 1,5 s |
| **2,4** | 100 | **5 a 9** | 0,932 | 6 nós, 11 conexões | 1,5 s |
| 2,8 | 100 | 1 a 4 | 0,967 | 2 nós, 4 conexões | 1,1 s |

**Como ler:** cada linha é **um** treino, então a diferença de fitness entre 2,4 e 2,8 pode ser sorte da semente. O 2,8 chegou mais alto em 100 gerações, com uma rede pequena e pouca diversidade: é a busca "gulosa", que afina rápido o que já tem. O 2,4 manteve redes maiores vivas, que é o que o treino precisa para descobrir a parte multiplicativa das senoides em 300 gerações. A escolha de 2,4 é uma aposta na diversidade. Para confirmar, rode cada valor com 3 sementes e compare as médias.

Para calibrar de novo, olhe a linha `Mean genetic distance` do console: o threshold costuma funcionar um pouco acima dessa média. No treino anterior a distância média ficava em 1,78 com threshold 3,0, e por isso todo mundo cabia numa espécie só.

### 3.7 `[DefaultStagnation]`

| Chave | Valor | O que faz | Por que este valor |
|---|---|---|---|
| `species_fitness_func` | `max` | Como medir o progresso de uma espécie: pelo seu melhor membro (`max`), pela média (`mean`), etc. | Uma espécie progride se o seu melhor membro melhora. |
| `max_stagnation` | `30` | Uma espécie sem melhora por 30 gerações seguidas é eliminada, e os seus lugares vão para as outras. | Em 300 gerações, cabem cerca de 10 ciclos de "tenta, não melhora, sai". Com 15, ideias lentas morreriam cedo. Com 100, espécies mortas ocupariam vaga por muito tempo. |
| `species_elitism` | `2` | As 2 melhores espécies nunca são eliminadas por estagnação. | Garante que a melhor linhagem sobreviva mesmo num platô. |

### 3.8 `[DefaultReproduction]`

| Chave | Valor | O que faz | Por que este valor |
|---|---|---|---|
| `elitism` | `2` | Os 2 melhores de cada espécie passam para a geração seguinte sem nenhuma mudança. | O melhor fitness nunca piora de uma geração para a outra. |
| `survival_threshold` | `0.2` | Só os 20% melhores de cada espécie podem ser pais. Numa espécie de 50, os 10 melhores. | Pressão de seleção forte, sem deixar a espécie inteira virar cópia de um só. |
| `min_species_size` | `2` | Toda espécie sobrevivente recebe pelo menos 2 vagas. | Uma espécie recém-criada não some na primeira geração por ter fitness médio baixo. |

---

## 4. Métricas: como ler cada número

### 4.1 Desvio-padrão

Mede o quanto os valores se espalham em torno da média: é a distância típica de um valor até a média.

**Exemplo:** a janela [10, 12, 14] tem média 12. As distâncias são −2, 0 e +2. O desvio-padrão é √((4 + 0 + 4) / 3) = **1,63**. Normalizada, a janela vira [−1,22, 0, +1,22], e o próximo valor (16) vira (16 − 12) / 1,63 = **+2,45**.

É a régua da normalização: "erro de 0,1" na escala normalizada quer dizer "0,1 desvio-padrão da janela". Numa sequência que oscila ±10 em torno da média, isso equivale a errar por volta de 1.

### 4.2 MSE (erro quadrático médio)

Mede o erro médio da previsão. Para cada janela, calcula (previsto − real)², e depois tira a média de todas as janelas. Elevar ao quadrado deixa todo erro positivo e pune mais os erros grandes.

**Exemplo:** três previsões com erros 0,1, −0,2 e 0,3 dão MSE = (0,01 + 0,04 + 0,09) / 3 = **0,047**.

A **raiz** do MSE volta para a escala do erro: √0,047 ≈ 0,22, então o erro típico é de 0,22 desvio-padrão. É essa raiz que se lê como "quanto a rede erra".

### 4.3 Fitness = 1 / (1 + MSE)

O NEAT quer um número que **aumente** quando a rede melhora, e o MSE diminui. A fórmula 1/(1+MSE) inverte o sentido e mantém o resultado entre 0 e 1. Uma rede que explode (devolve infinito) recebe 0.

| MSE | Fitness | Erro típico (raiz do MSE) | Leitura |
|---|---|---|---|
| 0,001 | 0,999 | 0,03 desvio | excelente |
| 0,005 | 0,995 | 0,07 desvio | o `fitness_threshold` deste projeto |
| 0,01 | 0,990 | 0,10 desvio | bom |
| 0,027 | 0,974 | 0,16 desvio | a melhor linha de base (diferenças finitas) |
| 0,1 | 0,909 | 0,32 desvio | fraco |
| 0,38 | 0,726 | 0,61 desvio | a linha de base "repete o último valor" |
| 1,0 | 0,500 | 1,00 desvio | ruim: erra por uma janela inteira |

A escala aperta perto de 1: subir de 0,97 para 0,99 corta o erro pela metade. Para comparar redes boas entre si, olhe o MSE, não o fitness.

### 4.4 Distância genética

Mede o quanto dois genomas diferem. O neat-python soma duas parcelas, uma para os nós e outra para as conexões, e cada parcela é:

```text
(0,5 × soma das diferenças nos genes que os dois têm  +  1,0 × nº de genes que só um tem)
──────────────────────────────────────────────────────────────────────────────────────────
                       nº de genes do genoma maior
```

Os números 0,5 e 1,0 são os dois `compatibility_*_coefficient`. A "diferença" entre dois genes iguais em etiqueta é a diferença de peso (ou de bias), mais 1 se a ativação, a agregação ou o estado habilitado forem diferentes.

**Exemplo:** duas redes sem ocultos, cada uma com 10 conexões e a mesma saída. Os pesos diferem em 0,8 em média, e o bias da saída difere em 1,0.
- Conexões: (0,5 × 10 × 0,8 + 1,0 × 0) / 10 = **0,40**
- Nós: (0,5 × 1,0 + 1,0 × 0) / 1 = **0,50**
- Distância = **0,90**, abaixo do threshold de 2,4, então são da mesma espécie.

Se uma delas ganha um nó oculto, ganha 1 nó e 2 conexões que a outra não tem, e a distância sobe para perto de 1,3. Com mais algumas mutações estruturais ela passa de 2,4 e funda uma espécie nova.

### 4.5 Espécie, estagnação e elitismo

- **Espécie:** grupo de genomas a menos de `compatibility_threshold` de distância do representante do grupo. Bom: 5 a 15 espécies. Ruim: 1 (sem proteção para inovações) ou dezenas (vagas pulverizadas).
- **Estagnação:** quantas gerações seguidas uma espécie passou sem melhorar o seu melhor fitness. A coluna `stag` do console mostra isso. Chegando em `max_stagnation` (30), a espécie é eliminada.
- **Elitismo:** cópias intactas dos melhores. Garante que o melhor fitness nunca desça, e é por isso que a linha azul do gráfico de fitness só sobe ou fica parada.

### 4.6 Linhas de base: a régua

Três preditores fixos, sem aprendizado, passando pelo mesmo cálculo de MSE que a rede. Números de um teste com 25 sequências por função (semente 42); entre parênteses, o tamanho da amostra em janelas:

| Família (janelas) | último valor | reta dos 2 últimos | diferenças finitas grau 4 |
|---|---|---|---|
| polinomial (3.000) | 0,386 | 0,0132 | 0,00000… (5 × 10⁻²⁹) |
| exponencial (750) | 0,383 | 0,0138 | 0,0000015 |
| logarítmica (750) | 0,0737 | 0,000134 | 0,000000023 |
| trigonométrica (1.500) | 0,512 | 0,259 | 0,107 |
| **todas (6.000)** | 0,378 | 0,0732 | **0,0267** (fitness 0,974) |

**Como ler:** o filtro de diferenças finitas já acerta com erro desprezível tudo que não é seno nem cosseno. A única folga que sobra para a rede está nas senoides (MSE 0,107 = erro típico de 0,33 desvio). Uma rede com fitness abaixo de 0,974 está perdendo para uma fórmula de 5 pesos fixos.

---

## 5. A recorrência exata: o que a rede pode descobrir

Com x andando de 1 em 1, cada família vira uma **recorrência linear**: o próximo valor é uma soma ponderada dos anteriores, sempre com os mesmos pesos.

### Polinômios até grau 4: pesos fixos para todos

```text
y₅ = y₀ − 5·y₁ + 10·y₂ − 10·y₃ + 5·y₄
```

Esta fórmula vale para **qualquer** reta, parábola, cúbica ou quártica, com quaisquer coeficientes. Ela vem do fato de que, num polinômio de grau 4, a 5ª diferença sucessiva é sempre zero.

**Exemplo** com y = x²: [0, 1, 4, 9, 16] → 0 − 5 + 40 − 90 + 80 = **25** ✓

Para a rede, isso são 5 conexões das 5 últimas entradas para a saída, com pesos 1, −5, 10, −10, 5, saída `identity`, bias 0 e **nenhum nó oculto**.

### Exponencial: pesos dependem da taxa de crescimento

Para y = a·e^(b·x) + c, chamando r = e^b:

```text
y₂ = (1 + r)·y₁ − r·y₀
```

**Exemplo** com y = 2ˣ + 3 (r = 2): [4, 5, 7] → 3 × 7 − 2 × 5 = **11** = 2³ + 3 ✓

### Seno e cosseno: pesos dependem da frequência

Para y = a·sen(b·x + c) + d:

```text
y₃ = (1 + 2·cos b)·(y₂ − y₁) + y₀
```

### Por que a normalização não estraga nada

Em todas as recorrências acima, os pesos **somam 1** (1 − 5 + 10 − 10 + 5 = 1; (1 + r) − r = 1; (1 + 2cos b) − (1 + 2cos b) + 1 = 1). Uma soma ponderada com pesos que somam 1 não muda se você subtrai a média e divide pelo desvio antes ou depois. Então a fórmula exata vale igual na escala normalizada que a rede enxerga.

### O que isso diz sobre o NEAT

| Família | Solução exata | Dificuldade para a rede |
|---|---|---|
| Polinomial | pesos fixos, 0 ocultos | baixa: é só achar 5 pesos |
| Exponencial | pesos dependem de r | média: o filtro fixo dos polinômios já acerta quase tudo (MSE 0,0000015) porque b é pequeno |
| Logarítmica | não há recorrência finita | baixa na prática: a curva é suave, e o filtro fixo erra 0,000000023 |
| Trigonométrica | pesos dependem de b | **alta**: a rede precisa **estimar cos b olhando a janela** e **multiplicar** essa estimativa pelos valores. É aqui que nós ocultos e a agregação `product` fazem diferença. |

O critério de sucesso do experimento fica concreto:
1. A rede ao menos redescobre o filtro dos polinômios? Sinal: MSE ≈ 0 nas famílias polinomial, exponencial e logarítmica.
2. A rede bate o filtro nas senoides? Sinal: MSE trigonométrico abaixo de 0,107.

---

## 6. Diagnóstico pelo console e pelos gráficos

### 6.1 O relatório de cada geração

Formato aproximado do que o `StdOutReporter` imprime:

```text
 ****** Running generation 42 ******

Population's average fitness: 0.81234 stdev: 0.09871
Best fitness: 0.93210 - size: (6, 11) - species 3 - id 11873
Average adjusted fitness: 0.613
Mean genetic distance 2.105, standard deviation 0.744
Population of 300 members in 7 species:
   ID   age  size   fitness   adj fit  stag
  ====  ===  ====  =========  =======  ====
     1   42    61      0.932    0.701     3
     3   30    48      0.921    0.655    12
   ...
Total extinctions: 0
Generation time: 1.482 sec (1.501 average)
```

| Linha | Como ler |
|---|---|
| `average fitness` / `stdev` | Média e espalhamento da população. Desvio alto quer dizer população variada. |
| `Best fitness … size: (6, 11)` | O melhor genoma e o seu tamanho: 6 nós e 11 conexões habilitadas. |
| `Mean genetic distance` | Distância média entre genomas. Compare com `compatibility_threshold` (2,4). |
| Tabela de espécies | `age` = gerações de vida, `size` = membros, `adj fit` = fitness médio reescalado (decide a cota de filhos), `stag` = gerações sem melhora. |
| `Total extinctions` | Quantas vezes **todas** as espécies morreram. Deve ficar em 0. |

### 6.2 Sintoma → causa → ajuste

```mermaid
flowchart TD
    S1["1 espécie só o treino inteiro"] --> A1["Threshold acima da distância média<br/>→ baixar compatibility_threshold"]
    S2["Dezenas de espécies com 5 a 10 membros"] --> A2["Threshold baixo demais<br/>→ subir compatibility_threshold"]
    S3["Rede vencedora com 1 a 3 conexões"] --> A3["Remoção vencendo a adição<br/>→ conn_delete_prob abaixo de conn_add_prob"]
    S4["Fitness parado por mais de 50 gerações"] --> A4["Pouca exploração<br/>→ mais pop_size, mais mutate_power<br/>ou max_stagnation menor"]
    S5["Previsão nunca passa de um teto"] --> A5["Saída com ativação limitada<br/>→ conferir activation da saída = identity"]
    S6["Fitness alto no treino, baixo no teste"] --> A6["Decorou as sequências de treino<br/>→ mais sequências por função"]
```

### 6.3 Os gráficos do notebook

- **Erro do melhor genoma (MSE, eixo logarítmico):** a linha do melhor deve descer em degraus. Degraus longos e planos são normais (o NEAT procura por tentativa). As linhas tracejadas são as linhas de base no teste: enquanto a rede estiver acima da verde (diferenças finitas), uma fórmula fixa ainda ganha dela. Se a linha de teste sobe enquanto a de treino desce, a rede está decorando o treino.
- **Espécies:** faixas que nascem, crescem e somem. Uma faixa única ocupando tudo repete o sintoma "1 espécie só".
- **Tamanho do melhor genoma:** neurônios ocultos e conexões ativas do vencedor de cada geração. Ficar em zero oculto por centenas de gerações quer dizer que a busca está afinando pesos, sem crescer.
- **DNA vencedor:** o genoma desenhado como rede, com o peso escrito em cada conexão e as entradas sem uso apagadas.
- **Pesos da janela:** enquanto a rede não tem neurônio oculto, ela é uma soma ponderada da janela, e o gráfico compara esses pesos com os das diferenças finitas (1, −5, 10, −10, 5). Barras coincidentes = a rede redescobriu a recorrência dos polinômios.
- **Erro de cada previsão:** o erro de cada passo, em desvios-padrão da janela, para a rede e duas linhas de base. Erro concentrado nas senoides é o esperado (seção 5).
- **Extrapolação:** cada preditor usa as próprias previsões como entrada, e o erro se acumula. A linha pontilhada é a continuação real. Uma rede que acerta o filtro polinomial extrapola polinômios por muitos passos. Nas senoides, a fase costuma escorregar.

---

## 7. Receitas de experimento

Cada receita muda uma coisa de cada vez. Rode com a mesma `seed` para comparar com o resultado anterior, e com 2 ou 3 sementes antes de concluir.

| Experimento | O que mudar | O que observar |
|---|---|---|
| Janela menor | `WINDOW_SIZE = 5` em `problems/next_value/windows.py` | Os polinômios ainda cabem (a recorrência usa 5 valores). As senoides ficam com menos informação para estimar a frequência. |
| Janela maior | `WINDOW_SIZE = 20` em `problems/next_value/windows.py` e `N_POINTS = 60` em `problems/next_value/__init__.py` | Mais contexto para as senoides, mais conexões para o NEAT afinar. |
| Só senoides | passar `TRIGONOMETRIC` em vez de `ALL_FUNCTIONS` em `build_train_sequences` (`problems/next_value/__init__.py`) e treinar com `--run trig` | O treino foca no único caso em que a rede pode bater o filtro. A tabela de teste mostra se ela bate. |
| Frequências mais altas | `"b": (0.5, 2.5)` em sine/cosine nas faixas de parâmetro | Com b perto de π, um período cabe em 2 pontos e a sequência fica quase aleatória para a rede. |
| Mais diversidade | `compatibility_threshold` 2,0 a 2,2 | Mais espécies, crescimento mais lento, chance maior de redes diferentes. |
| Busca gulosa | `compatibility_threshold` 2,8 | Menos espécies, afinação rápida de redes pequenas (ver a calibração da seção 3.6). |
| População maior | `pop_size = 600` | Mais exploração por geração. O tempo por geração dobra. |
| Sem multiplicação | `aggregation_options = sum` | Mostra quanto do ganho nas senoides vem do `product`. |
| Afinar os pesos por gradiente | `--tune-steps 20`, com `--tune-mode lamarckian` ou `baldwinian` | O erro cai bem mais rápido por geração, e cada geração custa mais tempo (seção 8). |
| Outra semente, ou outra taxa, sem editar o cfg | `--seed 1`, `--set conn_add_prob=0.8` | O treino grava as sobreposições e as mantém ao continuar (seção 8.4). |
| Uma configuração pronta | `--preset explore` ou `--preset refine` | O treino grava o preset numa fase e pode trocar de preset no meio, com `--new-phase` (seção 8.5). |
| Continuar um treino | rodar o mesmo comando de novo (`uv run train --problem next-value --method neat --run <nome>`) | O treino segue da última geração completa, com o cfg base atual e o preset, o `--set` e a afinação gravados na fase em curso. O estado é salvo a cada geração em `runs/next_value/<nome>/state.pkl`. |

---

## 8. Afinação por gradiente: NEAT + Adam

### 8.1 O que é

No NEAT puro, os pesos mudam por sorteio: a mutação soma um número aleatório a um peso, e a seleção guarda o que deu certo. É lento para acertar números, porque a maior parte dos sorteios piora a rede. A **afinação** dá a cada genoma, antes de ele receber o fitness, alguns passos de **gradiente**: em vez de sortear, calcula para qual lado cada peso deve andar para o erro (o MSE) cair, e anda um pouquinho nesse sentido. O NEAT segue responsável pela forma da rede (quais neurônios e conexões existem); a afinação cuida dos números.

- **Gradiente:** a direção em que o erro cai mais rápido. Exemplo: se aumentar um peso de 1,38 para 1,39 faz o MSE cair de 0,0300 para 0,0290, esse peso tem gradiente apontando para cima, e a afinação o aumenta.
- **Adam:** o método que decide o tamanho de cada passo. Aqui ele anda em torno de **0,01** por passo em cada peso e em cada bias (o número somado no fim de cada neurônio). Em 20 passos, um peso anda no máximo uns 0,2.
- **`--tune-steps N`:** quantos passos por genoma, a cada geração. `0` (o padrão) é o NEAT puro, sem nenhuma afinação. Valor razoável para começar: 20. Mais passos afinam melhor e custam mais tempo.

A afinação usa as mesmas janelas de treino do fitness. Dos N+1 conjuntos de pesos que ela vê (o original e os N depois de cada passo), fica o de **menor MSE de treino**. Por isso afinar nunca piora um genoma, e um passo que desse erro numérico (inf ou NaN) é simplesmente descartado. O fitness do genoma é 1 / (1 + MSE) desse melhor conjunto.

### 8.2 Lamarckiana × baldwiniana

Depois de afinar, o que fazer com os pesos novos? Os nomes vêm de duas ideias antigas da biologia.

| Modo | O que acontece | Analogia |
|---|---|---|
| `lamarckian` (padrão) | Os pesos afinados **voltam ao genoma**. Os filhos herdam o que o pai aprendeu. Os pesos continuam dentro dos limites `weight_min_value`/`weight_max_value` e `bias_min_value`/`bias_max_value` do cfg. | O pai aprende uma habilidade e os filhos já nascem sabendo. |
| `baldwinian` | O genoma **fica com os pesos de antes**. Só o fitness reflete a afinação: a rede é pontuada pelo que ela consegue ser depois de afinada. | Os filhos nascem sem saber, mas quem nasce com facilidade para aprender se sai melhor e tem mais filhos. |

Na lamarckiana a busca de estrutura enxerga redes já afinadas e os pesos acumulam melhoria geração após geração. Na baldwiniana a evolução favorece estruturas fáceis de afinar, sem carregar os pesos. Qual funciona melhor neste problema é o que o experimento dos quatro braços do [TRAINING.md](TRAINING.md#experimento-afinação-por-gradiente-próximo-valor-4-braços) mede.

Duas consequências para ler os resultados:

- **Espécies.** A distância genética entre dois genomas inclui a diferença dos pesos ([seção 4.4](#44-distância-genética)). Na lamarckiana a afinação mexe nos pesos e, com isso, pode juntar ou separar espécies. Vale acompanhar o número de espécies por geração no console e no notebook.
- **O que o notebook mostra.** Ele analisa a rede **como foi pontuada**. Num treino baldwiniano o genoma salvo tem os pesos de antes da afinação, então o notebook refaz a mesma afinação (mesmos passos, mesmas janelas) antes de desenhar a rede e calcular o erro. Na lamarckiana e no NEAT puro, o genoma salvo já é a rede pontuada.

### 8.3 Custo

Cada geração de 300 genomas leva cerca de 0,3 s no NEAT puro e cerca de 5 s com 20 passos num processo só, porque cada passo calcula a rede inteira nas 6.000 janelas de treino e o gradiente dela. Por isso os genomas se dividem entre processos, um por núcleo físico (`--workers`, padrão metade das threads da máquina): num i9-12900KF, com 12 processos, a geração cai para menos de 1 s, mais uns 5 s na primeira geração de cada sessão, enquanto os processos sobem. Cada genoma continua afinado numa thread só, então o resultado é o mesmo com qualquer número de processos.

### 8.4 `--set`: trocar uma chave do cfg sem mexer no arquivo

`--set chave=valor` sobrepõe uma chave do `config/neat.cfg` só para aquele treino, pelo nome da chave, sem a seção. Pode repetir: `--set conn_add_prob=0.8 --set seed=1`. Uma chave que não existe no cfg dá erro com a lista das válidas.

As sobreposições ficam gravadas na fase em curso do treino (seção 8.5) e valem em toda retomada. Continuar com `--set`, `--tune-steps`, `--tune-mode` ou `--preset` diferentes dos gravados para com erro e mostra os dois valores, para não misturar dois treinos num só; `--new-phase` é o jeito deliberado de trocar. Continuar sem passar as flags usa os gravados. O `--set` vence o preset: ele é o último ajuste, por cima de tudo, menos do número de entradas, que vem do problema.

Serve, por exemplo, para rodar várias sementes (`--set seed=1`, `--set seed=2`) e para a "divisão de trabalho": NEAT mexendo mais na estrutura e menos nos pesos (`--set conn_add_prob=0.8 --set node_add_prob=0.5 --set weight_mutate_rate=0.2`), enquanto a afinação cuida dos pesos.

### 8.5 Presets e fases: configurações prontas e a troca no meio do treino

Um **preset** é uma configuração pronta do NEAT, guardada num arquivo em `config/presets/<nome>.cfg`. Ele traz só as chaves que mudam em relação ao `config/neat.cfg` (a base), então o arquivo é curto e mostra de relance o que aquele jeito de treinar muda. `--preset NOME` escolhe um (`explore` ou `refine`). Quem vence, do mais fraco ao mais forte: o `config/neat.cfg`, o preset, o `--set`, e por fim o número de entradas, que vem do problema. Um preset com uma chave que não existe no cfg, ou com `num_inputs`, dá erro com o nome do preset.

**`explore` (explorar).** Muita mutação de estrutura e população grande: as redes mudam bastante de uma geração para a outra, e o treino testa muitas formas diferentes. Serve para achar o jeito geral da solução.

**`refine` (refinar).** A estrutura quase não muda e os pesos andam em passos pequenos. Serve para lapidar uma rede que já tem a forma certa. Combina com `--tune-steps 20` (seção 8.1), que afina os pesos por gradiente.

| Chave | Base | `explore` | `refine` | Por que |
|---|---|---|---|---|
| `pop_size` | 300 | 1000 | 1000 | Mais redes por geração, mais variedade. O `refine` mantém o valor para a troca não mexer na população. |
| `compatibility_threshold` | 2,4 | 3,0 | 3,0 | Quão parecidas duas redes precisam ser para contarem como da mesma espécie. Mais alto, menos espécies e maiores. Igual nos dois, para a troca não refazer as espécies. |
| `node_add_prob` | 0,2 | 0,5 | 0,02 | Chance de nascer um neurônio novo. Alta para explorar formas, quase zero para não bagunçar o que já funciona. |
| `conn_add_prob` | 0,5 (igual) | 0,5 (igual) | 0,05 | Chance de nascer uma conexão nova. |
| `node_delete_prob` | 0,1 (igual) | 0,1 (igual) | 0,02 | Chance de um neurônio sumir. |
| `conn_delete_prob` | 0,2 | 0,25 | 0,05 | Chance de uma conexão sumir. Um pouco mais alta no `explore`, para a rede também enxugar. |
| `activation_mutate_rate` | 0,1 | 0,2 | 0,0 | Chance de um neurônio trocar de função (tanh, sin...). No `refine` as funções ficam fixas. |
| `aggregation_mutate_rate` | 0,05 | 0,1 | 0,0 | Chance de um neurônio trocar entre somar e multiplicar as entradas. |
| `weight_mutate_power` e `bias_mutate_power` | 0,5 | 1,0 | 0,1 | O tamanho do empurrão quando um peso ou bias muda. Grande para saltar, pequeno para ajuste fino. |
| `weight_replace_rate` e `bias_replace_rate` | 0,1 (igual) | 0,1 (igual) | 0,0 | Chance de o peso ser sorteado do zero em vez de ajustado. No `refine` isso só desfaria o ajuste fino. |
| `response_mutate_rate` e `response_mutate_power` | 0,0 | 0,5 e 0,5 | 0,0 | O `explore` deixa o ganho do neurônio (o `response`) mudar; o `refine` o congela. |
| `max_stagnation` | 30 | 30 (igual) | 50 | Gerações sem melhora até uma espécie ser eliminada. No `refine` os ganhos são pequenos e lentos, então a espécie recebe mais paciência. |
| limites de `weight`, `bias` e `response` | ±30 | ±300 | ±300 | Até onde um número pode crescer. Iguais nos dois, para o `refine` não cortar valores que cresceram no `explore`. |

Onde está escrito "(igual)", o preset não tem a chave: vale a base.

**Fases.** O treino guarda o histórico de como foi configurado em **fases**. Cada fase registra a geração em que começou, o preset, uma cópia dos valores do preset naquele momento, o `--set`, o `--tune-steps` e o `--tune-mode`. Três consequências:

- **Continuar igual continua a fase.** Rodar o mesmo comando de novo, ou sem passar nenhuma dessas opções, segue na fase em curso. Opção não passada vale o que a fase já tem.
- **A fase usa a cópia, não o arquivo.** Editar `config/presets/refine.cfg` depois não muda um treino em andamento. Continuar pedindo o preset com o arquivo editado conta como valor diferente e para com erro, mostrando os dois.
- **Trocar de valores é sempre deliberado.** Continuar pedindo valores diferentes dos da fase para com erro. `--new-phase` abre uma fase nova a partir da geração atual. A fase nova vale só com o que o comando pede: o que não for pedido volta ao padrão (sem preset, sem `--set`, `--tune-steps 0`), e só a semente (`seed`) continua. `--new-phase` num treino que ainda não existe dá erro.

Receita **explorar e depois refinar**:

```bash
uv run train --problem next-value --method neat --run divisao --preset explore --generations 300
uv run train --problem next-value --method neat --run divisao --preset refine --tune-steps 20 --new-phase --generations 600
```

`--generations` conta as gerações **de cada comando**, não o total do treino nem o da fase: o primeiro comando roda 300 gerações (da 0 à 299), e o segundo abre a fase `refine` na geração 300 e roda mais 600 (da 300 à 899). Os treinos antigos, gravados antes das fases, abrem como uma fase só, sem preset.

No notebook, os gráficos de evolução e de espécies marcam o início de cada fase com uma linha vertical e o nome do preset, e o resumo do treino lista as fases numa tabela.

### 8.6 `--minutes`: comparar pelo relógio

Com afinação, uma geração custa muito mais que no NEAT puro, então comparar "400 gerações contra 400 gerações" favorece quem gasta mais tempo. `--minutes M` para o treino depois de M minutos de relógio, somando as sessões do mesmo treino (pausar e continuar não zera a conta). Assim o NEAT puro pode rodar o mesmo tempo que o braço com afinação gastou, e a comparação fica justa: o que cada método consegue com o mesmo tempo de máquina. O treino para ao fim da geração que passou do limite, com o estado salvo.
