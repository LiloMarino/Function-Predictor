# Decisões do Function Predictor

Companion do [ROADMAP.md](ROADMAP.md). Aqui mora o porquê: as necessidades (`N#`) e as decisões que valem para o projeto inteiro (`D#`). O que construir, em que ordem e em que estado mora no ROADMAP, nos itens (`F#`) e marcos (`M#`). Os dois documentos concordam sempre sobre IDs e status de `D#`; o ROADMAP é gerado por script.

**Última mudança:** EvoX descartado (F4): o projeto quer evolução que descubra a topologia; D1 segue em aberto até o benchmark F3.

## Contexto

Redes evoluídas com NEAT (neat-python) que veem uma janela de valores de uma sequência gerada por uma função matemática e preveem o próximo valor, sem ver a fórmula. O que já existe:

- o experimento "próximo valor" (`src/function_predictor/next_value.py`), treinado no terminal com `uv run train-next-value`, com o estado salvo a cada geração e retomada idêntica ao treino direto;
- o notebook `notebooks/next_value.ipynb`, que só carrega um treino salvo e analisa o vencedor;
- três linhas de base fixas (último valor, reta dos 2 últimos, diferenças finitas de grau 4) que servem de régua para toda rede;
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

## Decisões

### D1 — Motor de NEAT para populações grandes
**Status:** 🔍 Em aberto

**Decisão:** em aberto entre o neat-python com o avaliador vetorizado (CPU, Windows) e o TensorNEAT (JAX na GPU, que no Windows só roda dentro do WSL2). O benchmark F3 decide.
**Por quê:** a escolha vale para todo experimento seguinte com NEAT: muda o formato do genoma, o ambiente (Windows ou WSL) e o tamanho de população viável.
**Consequências:** trocar para o TensorNEAT implica reescrever treino, salvamento e notebook em cima do formato de genoma dele.
