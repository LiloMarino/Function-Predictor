# Decisões do Function Predictor

Companion do [ROADMAP.md](ROADMAP.md). Aqui mora o porquê: as necessidades (`N#`) e as decisões que valem para o projeto inteiro (`D#`). O que construir, em que ordem e em que estado mora no ROADMAP, nos itens (`F#`) e marcos (`M#`). Os dois documentos concordam sempre sobre IDs e status de `D#`; o ROADMAP é gerado por script.

**Última mudança:** F2 concluído: a especiação do NEAT calcula as distâncias em lote, e a consequência da D2 sobre o gargalo das populações grandes foi atualizada.

## Contexto

Modelos que veem dados gerados por uma função matemática e tentam reproduzi-la sem ver a fórmula. O projeto é uma grade problema × método: `uv run train --problem <problema> --method <método> --run <nome>`, com o estado salvo a cada passo e retomada idêntica ao treino direto. O que já existe:

- dois problemas: "próximo valor" (`problems/next_value/`, uma janela de 10 valores de qualquer família prevê o 11º) e "aproximar f(x)" (`problems/fx/`, uma função por treino, x entra e f(x) sai);
- três métodos: NEAT (evolui forma e pesos da rede, com ou sem afinação dos pesos por Adam), MLP com poda (rede cheia treinada por gradiente e depois podada) e PySR (busca simbólica, devolve a fórmula);
- um notebook por problema (`notebooks/next_value.ipynb`, `notebooks/fx.ipynb`), que carrega um treino salvo de qualquer método e o compara com as réguas fixas do problema;
- a aula `docs/NEAT_GUIDE.md`, com cada chave do `neat.cfg` explicada.

O primeiro treino longo (400 gerações, população 300) ganhou das diferenças finitas no geral (MSE 0,0114 contra 0,0205 no teste) graças às senoides, mas parou de melhorar na geração 153. Um ajuste por mínimos quadrados mostrou que uma soma ponderada dos 10 valores chega a MSE 0,0000026: o teto não é do modelo, é da busca, que não acha pesos grandes e precisos por mutação aleatória.

## Necessidades

**N1. Saber se a evolução de topologia redescobre a regra de uma sequência ⭐**
Dada uma janela de valores, a rede evoluída consegue prever o próximo melhor do que fórmulas fixas? Até onde ela chega, e o que a impede de ir além: o modelo, a busca ou o problema?

**N2. Rodar evolução de topologia com populações grandes em tempo razoável ⭐**
Populações de mais de 1.000 indivíduos, sem a CPU ficar a 100% por horas num problema simples. Vale para este projeto e para os próximos com NEAT: saber qual ferramenta roda mais rápido e até onde dá para escalar.

**N3. Saber se uma rede aproxima f(x) dentro e fora do intervalo de treino**
Com entrada x e saída f(x), uma rede por função: ver na prática que ela acerta dentro do intervalo em que treinou e erra fora, porque aprende a forma da curva e não a fórmula.

**N4. Descobrir a fórmula exata que gerou a sequência**
Uma busca que devolva uma expressão como `3x² + 1`. Resolve os dois problemas anteriores de forma exata, desde que a fórmula real caiba no vocabulário de operações da busca.

**N5. Acompanhar e entender cada treino**
Ver o treino ao vivo, pausar e continuar, ver o DNA vencedor e ler cada métrica sabendo o que é bom e o que é ruim.

**N6. Rodar um treino sem decorar comandos**
Escolher problema, método, função e duração sem ler o README inteiro nem montar uma combinação de opções que para com erro, e alternar entre configurações de NEAT prontas (explorar muito, refinar) sem editar o cfg à mão.

## Decisões

### D2 — Motor de NEAT: neat-python
**Status:** ✅ Decidida

**Decisão:** neat-python na CPU, com o avaliador vetorizado (F1) e a afinação dos pesos por Adam em PyTorch (F5). Substitui a D1 (TensorNEAT).
**Por quê:** o TensorNEAT não instala de forma reprodutível (repositório fora do GitHub desde 2026-12-03 e fora do PyPI). No i9-12900KF o neat-python faz a mesma conta (mesma semente, mesmas espécies) 2,0 vezes mais rápido que no PC do benchmark F3: população 1.000 com 100 gerações, de 44,3 s para 21,0 s; população 10.000, gerações 1 a 10, de 36,6 s para 18,4 s. Isso projeta uns 19,5 s por geração (mediana) na população 10.000, contra 29,4 s do TensorNEAT com teto de 400 espécies na mesma GTX 1660 SUPER. O neat-python também não tem teto de nós, conexões ou espécies, e a afinação por gradiente já roda nele.
**Consequências:** em população grande o gargalo era a especiação, em Python puro; desde o F2 ela calcula as distâncias em lote, com as mesmas espécies. A projeção da população 10.000 vem de 10 gerações: o benchmark completo (`benchmarks/neat_python_bench.py --pop 10000`) confirma. Reabre com uma placa de vídeo nova e um motor de NEAT em GPU que instale.

