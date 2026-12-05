# Decisões do Function Predictor

Companion do [ROADMAP.md](ROADMAP.md). Aqui mora o porquê: as necessidades (`N#`) e as decisões que valem para o projeto inteiro (`D#`). O que construir, em que ordem e em que estado mora no ROADMAP, nos itens (`F#`) e marcos (`M#`). Os dois documentos concordam sempre sobre IDs e status de `D#`; o ROADMAP é gerado por script.

**Última mudança:** D1 ganhou nota: o repositório do TensorNEAT saiu do GitHub, e o neat-python segue como motor dos experimentos enquanto ele não volta.

## Contexto

Redes evoluídas com NEAT (neat-python) que veem uma janela de valores de uma sequência gerada por uma função matemática e preveem o próximo valor, sem ver a fórmula. O que já existe:

- o problema "próximo valor" (`src/function_predictor/problems/next_value/`), treinado no terminal com `uv run train --problem next-value --method neat` (ou `--method mlp`), com o estado salvo a cada passo e retomada idêntica ao treino direto;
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
**Status:** ✅ Decidida

**Decisão:** TensorNEAT (JAX na GPU, dentro do WSL2), com teto de 400 espécies na população de 10.000. O teto de nós, que conta as 10 entradas, é parâmetro de cada experimento.
**Por quê:** no benchmark F3 ele roda de 1,2 a 1,6 vez mais rápido que o neat-python com especiação parecida e população 10.000, e a rede em JAX é diferenciável, o que o ajuste de pesos por gradiente (F5) precisa. Em população 1.000 e 3.000 o benchmark mediu só o teto de 100 espécies, em que o neat-python é mais rápido com 50 nós.
**Consequências:** treino, salvamento e notebook passam para o formato de genoma do TensorNEAT. Os tetos são fixos durante o treino: com as vagas de espécie cheias, os genomas sem espécie vão todos para a última, então o número de espécies é acompanhado e o teto fica acima dele.
**Nota (2026-12-05):** o repositório do TensorNEAT no GitHub responde 404 desde 2026-12-03 e o pacote não está no PyPI, então ele não instala de forma reprodutível. Enquanto isso, o neat-python segue como motor dos experimentos, o F14 fica sem prioridade e o ajuste de pesos por gradiente (F5) roda sobre o neat-python, na CPU. A decisão volta à mesa quando o repositório voltar ou com um novo benchmark na próxima máquina, porque no F3 o neat-python já era mais rápido em população de até 3.000 com 50 nós, e ele não tem teto de tamanho de rede.
