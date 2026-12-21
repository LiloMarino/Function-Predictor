<!-- ARQUIVO GERADO POR scripts/roadmap.py (skill feature-roadmap) -- NÃO EDITAR À MÃO. -->

> ⚠️ **Este arquivo é gerado automaticamente — não edite manualmente.** Toda mudança (inserir/atualizar/concluir/descartar/remover um item, cadastrar ou atualizar uma necessidade/decisão/marco, o cabeçalho) passa por `scripts/roadmap.py` (ver `SKILL.md`); uma edição direta aqui é sobrescrita sem aviso na próxima regeneração.

# Roadmap do Function Predictor

> Kanban do projeto, segue a metodologia da skill `feature-roadmap`. Companion: [DECISIONS.md](DECISIONS.md) — lá está o "porquê" (necessidades `N#` e decisões `D#`); aqui fica só o "o quê construir, em que ordem e em que estado está".
>
> **Regra de sincronização:** os dois documentos usam os mesmos IDs (`N#`, `D#`) e devem sempre concordar sobre a decisão vigente de cada item.
>
> **Arquivo morto:** [DECISIONS_ARCHIVE.md](DECISIONS_ARCHIVE.md) — itens encerrados saem dos dois documentos pra lá, inteiros. Consulta por ID.
>
> **Última mudança (2026-12-21):** F19 concluído: a afinação do NEAT (--tune-steps) divide os genomas entre processos, cerca de 5,5 vezes mais rápida por geração com o mesmo resultado.

## Glossário

> Descrição completa de cada `N#`/`D#` em `DECISIONS.md`; `F#` é espelho do kanban abaixo. "Condiciona" é derivado dos cards: as `F#` que citam aquele `N#`/`D#`.

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **N1** | — | Saber se a evolução de topologia redescobre a regra de uma sequência ⭐ | — | [F16](#f16) | — | — | — |
| **N2** | — | Rodar evolução de topologia com populações grandes em tempo razoável ⭐ | — | [F2](#f2), [F19](#f19) | — | — | — |
| **N3** | — | Saber se uma rede aproxima f(x) dentro e fora do intervalo de treino | — | — | — | — | — |
| **N4** | — | Descobrir a fórmula exata que gerou a sequência | — | — | — | — | — |
| **N5** | — | Acompanhar e entender cada treino | — | — | — | — | — |
| **N6** | — | Rodar um treino sem decorar comandos | — | [F16](#f16), [F17](#f17), [F18](#f18) | — | — | — |
| [**F2**](#f2) | Performance | Especiação do neat-python em população grande | M1 | — | Médio | Bom | ⏳ |

<details>
<summary><strong>Concluído / decidido / descartado (5 itens — clique pra expandir)</strong></summary>

| ID | Tipo | Resumo | Marco | Condiciona (F#) | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **D2** | — | Motor de NEAT: neat-python | — | [F2](#f2), [F16](#f16), [F19](#f19) | — | — | ✅ |
| [**F16**](#f16) | Feature | Presets de NEAT em arquivo, com fases gravadas no treino | M4 | — | — | — | ✅ |
| [**F17**](#f17) | Feature | Treino guiado no terminal | M4 | — | — | — | ✅ |
| [**F18**](#f18) | Docs | README enxuto, com a referência de treino em docs | M4 | — | — | — | ✅ |
| [**F19**](#f19) | Performance | Afinação dos genomas em paralelo, um processo por núcleo | M1 | — | — | — | ✅ |

</details>

---

## 🚦 Livre pra pegar

> Derivado do grafo de dependências: os itens que podem ser pegos agora, com toda dependência já ✅. A ordem segue o plano: primeiro os itens de cada versão (ou marco) na ordem dele, depois o resto pelo "Destrava", que é quantos itens em aberto esperam por aquele, direta ou indiretamente. 💤 (sem prioridade) e 🚫 não entram.

| ID | Tipo | Resumo | Marco | Destrava | Esforço | Custo-benefício | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**F2**](#f2) | Performance | Especiação do neat-python em população grande | M1 · 3º | 0 | Médio | Bom | ⏳ |

---

## 🧭 Marcos

### M4 — Treino fácil de rodar e de afinar

> **Objetivo:** Escolher o treino num terminal guiado e alternar presets de NEAT (explorar, refinar) com cada fase registrada no treino.
>
> **Serve:** N6, N1
>
> **Progresso:** 3/3 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | [**F16**](#f16) | Feature | Presets de NEAT em arquivo, com fases gravadas no treino | — | ✅ Concluído |
| 2 | [**F17**](#f17) | Feature | Treino guiado no terminal | — | ✅ Concluído |
| 3 | [**F18**](#f18) | Docs | README enxuto, com a referência de treino em docs | — | ✅ Concluído |

### M1 — Evolução em massa

> **Objetivo:** Treinar NEAT com 1.000+ indivíduos em minutos e saber qual motor usar daqui para frente.
>
> **Serve:** N2
>
> **Progresso:** 3/4 concluídos

| # | ID | Tipo | Resumo | Depende de | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | **F1** | Performance | Avaliador vetorizado: todas as janelas de uma vez | — | 📦 Arquivado |
| 2 | [**F19**](#f19) | Performance | Afinação dos genomas em paralelo, um processo por núcleo | — | ✅ Concluído |
| 3 | [**F2**](#f2) | Performance | Especiação do neat-python em população grande | — | ⏳ Pendente |
| 4 | **F3** | Spike | Benchmark de NEAT: neat-python vetorizado × TensorNEAT na GPU | — | 📦 Arquivado |

---

## ⏳ Pendente

| ID | Tipo | Resumo | Serve | D# | Marco | Depende de | Esforço | Risco | Valor | Custo-benefício |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F2** | Performance | Especiação do neat-python em população grande | N2 | D2 | M1 | — | Médio | Médio | Alto | Bom |

<a id="f2"></a>
**F2 — Especiação do neat-python em população grande.** Com o neat-python como motor (D2), a especiação é o gargalo das populações grandes: ela compara cada genoma com o representante de cada espécie em Python puro, e o custo cresce com população × espécies. No benchmark F3 (PC antigo, população 10.000, semente 1), a geração ia de 3,8 s (gerações 1 a 10, ~5 espécies) a 47 s (gerações 91 a 100, ~360 espécies), enquanto a avaliação vetorizada do F1 cresce só com a população (0,60 s com 3.000 genomas). Os presets de mais mutação (F16) tendem a formar mais espécies e pesam ainda mais aqui.

Plano, pela skill `performance-tuning`: (1) o usuário roda `uv run train --problem next-value --method neat --run especiacao_10k --seed 1 --generations 100 --set pop_size=10000 --set no_fitness_termination=True`, que salva a população a cada geração; (2) a medição parte de uma cópia desse treino na geração 100 e cronometra 5 gerações a mais, código antigo num worktree lado a lado com o novo, 2 rodadas, o que cabe em 10 minutos; um cProfile de uma dessas gerações separa avaliação, distância entre genomas, especiação e reprodução; (3) atacar o que o perfil apontar entre os candidatos: cache das distâncias já calculadas, distância calculada sobre vetores numpy dos genes em vez de dicionários, e comparar primeiro com a espécie da geração anterior; (4) conferir a saída: mesmas espécies e mesmo melhor genoma bit a bit, direto e pausado no meio.

**Aceite:** as 5 gerações a partir da geração 100 da população 10.000 em menos da metade do tempo do código atual, com a mesma população bit a bit.

---

## 🔍 Em avaliação

> Nenhum item neste status.

---

## 💤 Sem prioridade

> Nenhum item neste status.

---

## ✅ Concluído

| ID | Tipo | Resumo | Serve | D# | Marco |
| --- | --- | --- | --- | --- | --- |
| **F16** | Feature | Presets de NEAT em arquivo, com fases gravadas no treino | N1, N6 | D2 | M4 |
| **F17** | Feature | Treino guiado no terminal | N6 | — | M4 |
| **F18** | Docs | README enxuto, com a referência de treino em docs | N6 | — | M4 |
| **F19** | Performance | Afinação dos genomas em paralelo, um processo por núcleo | N2 | D2 | M1 |

<a id="f16"></a>
**F16 — Presets de NEAT em arquivo, com fases gravadas no treino.** O usuário passa a escolher uma configuração pronta de NEAT pelo nome (`--preset explore` ou `--preset refine`) e a trocar de preset no meio de um treino, por exemplo explorar nas primeiras 200 gerações e refinar depois, com cada trecho registrado no treino.

Mecanismo: cada preset é um arquivo em `config/presets/<nome>.cfg` com só as chaves que mudam em relação ao `config/neat.cfg`, que segue como base. A ordem de quem vence é base < preset < `--set` < entradas do problema, pelo mesmo caminho de sobreposição por nome de chave que o `--set` já usa. O treino passa a gravar uma lista de fases (geração de início, nome do preset, os valores do preset naquele momento, `--set`, `--tune-steps`, `--tune-mode`). Continuar com os mesmos valores segue a fase atual. Valores diferentes continuam parando com erro, e `--new-phase` abre uma fase nova na geração atual: assim a troca é sempre deliberada, e pausar e continuar dá o mesmo treino que rodar direto, inclusive atravessando a troca. Os valores do preset ficam copiados na fase: editar o arquivo depois não muda um treino já feito, e continuar com o arquivo editado pede `--new-phase`. Os treinos que já existem abrem como uma fase só, sem preset. O notebook marca o início de cada fase nos gráficos de evolução e de espécies e lista as fases numa tabela. Módulos: `neat_core/trainer.py` (fases no estado e na checagem), `methods/neat_method.py` (opções), `neat_core/visualizer.py` e os dois notebooks, `docs/NEAT_GUIDE.md` (uma seção com cada valor dos presets e o porquê).

Valores. `explore`: população 1.000; `node_add_prob` 0,5, `conn_add_prob` 0,5, `conn_delete_prob` 0,25, `node_delete_prob` 0,1; `activation_mutate_rate` 0,2; `aggregation_mutate_rate` 0,1; `weight_mutate_power` e `bias_mutate_power` 1,0; response mutando (taxa 0,5, força 0,5); limites de peso, bias e response em ±300; `compatibility_threshold` 3,0. `refine`: população 1.000 e `compatibility_threshold` 3,0 (iguais ao explore, para a troca não refazer as espécies); estrutura quase parada (`node_add_prob` 0,02, `conn_add_prob` 0,05, `node_delete_prob` 0,02, `conn_delete_prob` 0,05); funções fixas (`activation_mutate_rate` e `aggregation_mutate_rate` 0, response sem mutar); pesos e bias com força 0,1 e sem sorteio do zero (`replace_rate` 0); `max_stagnation` 50. O refinar combina com `--tune-steps 20`, que afina os pesos por gradiente. O `config/neat.cfg` volta aos valores dos protocolos (população 300), que os treinos em andamento releem ao continuar.

Verificação em escala reduzida: explore por 3 gerações e refine por 3 com `--new-phase`, direto e pausado no meio de cada fase, dão o mesmo histórico e a mesma população bit a bit; um treino que já existe abre e continua sem mudança; o notebook roda num treino com duas fases. Serve N1 e N6; condicionado por D2.

<a id="f17"></a>
**F17 — Treino guiado no terminal.** `uv run train` sem opções, num terminal, abre um passo a passo que só oferece combinações válidas e termina rodando o treino. Com opções, o comando segue como hoje, e o `--set` continua só na linha de comando.

Passos, cada um com "Voltar": (1) problema; (2) no f(x), a função, ou "todas as 8, uma depois da outra", com um treino por função chamado `<função>_<método>`; (3) método, cada um com uma linha do que faz; (4) treino novo, com nome sugerido, ou continuar um que existe em `runs/<problema>/` desse método, com a geração em que parou; (5) as opções do método: no NEAT o preset (F16), se abre uma fase nova ao continuar e se afina os pesos com Adam; na MLP, poda ou rede cheia; no PySR, as iterações e o modo paralelo; (6) a duração: gerações ou iterações, minutos, ou até o Ctrl+C; (7) a tela de resumo com o comando equivalente e "Rodar?". Ao terminar, "Próximos passos" mostra o notebook que abre esse treino e o comando para continuar. Esc e Ctrl+C num passo saem sem rodar nada.

Mecanismo, no modelo do painel dos repositórios SupremeBackup e kara: questionary e rich como dependências, um módulo `interactive.py` com uma função por passo e um `prompts.py` com import tardio do questionary (quem passa opções não paga o import). O passo a passo monta a mesma lista de argumentos da linha de comando e chama o `main` do `train`, então as validações de hoje (opção de outro método, valores diferentes dos gravados) continuam num lugar só. As escolhas de cada passo vêm do código: problemas, métodos e funções dos registros que já existem, presets dos arquivos em `config/presets/`. A conferência fica num teste com um dublê do prompter, que percorre cada caminho e compara a lista de argumentos montada com o comando escrito à mão. Serve N6.

<a id="f18"></a>
**F18 — README enxuto, com a referência de treino em docs.** Para quem chega ao repositório e para o usuário na hora de rodar. O README fica com o que o projeto é, a instalação, o `uv run train` guiado, uma tabela dos dois problemas e dos três métodos com uma linha cada, os notebooks e os links. A tabela de todas as opções do `train`, os comandos de cada experimento e os protocolos (afinação por gradiente, 8 funções × 3 braços, PySR, presets e fases) mudam para `docs/TRAINING.md`, uma seção por experimento, com o comando equivalente de cada caminho do passo a passo. A estrutura de pastas e o roteiro saem do README, porque o roteiro mora no ROADMAP. A aula `docs/NEAT_GUIDE.md` segue como está, com link a partir dos dois. Serve N6.

<a id="f19"></a>
**F19 — Afinação dos genomas em paralelo, um processo por núcleo.** Com `--tune-steps`, os genomas de cada geração se dividem entre processos; o NEAT puro segue avaliando no processo principal. `PopulationTuner` (`neat_core/tuner.py`) abre um pool `spawn` por sessão de treino e devolve o fitness de cada genoma; no modo lamarckiano, o processo principal grava os pesos afinados no genoma. O cfg, os dados e os passos chegam a cada processo uma vez, por uma fila: a partida do processo leva só a fila, porque o Windows abre os processos um depois do outro enquanto o que vai na partida passa do buffer do pipe (4 KB), e isso custava 24 s para subir 24 processos. A espera pelo lote é em fatias de 0,1 s, para o Ctrl+C chegar ao processo principal, e os processos ignoram o Ctrl+C e são encerrados pelo principal. `--workers N` (`methods/neat_method.py`) escolhe quantos processos, fica fora do estado gravado e tem padrão de metade das threads da máquina, um por núcleo físico: no i9-12900KF (8 núcleos de desempenho, 8 de eficiência, 24 threads), 300 genomas afinavam em 1,1 s com 8 processos, 1,3 s com 12, 1,6 s com 16 e 1,9 s com 24, e o mesmo com OpenMP e MKL presos a uma thread. `docs/TRAINING.md` e a seção 8 do `docs/NEAT_GUIDE.md` explicam a opção.

Medição (next-value, população 300, `--tune-steps 20`, 3 gerações, 2 rodadas; código anterior num worktree pelo mesmo script): geração 2 de 4,51 e 4,44 s para 0,87 e 0,76 s; geração 3 de 4,95 e 4,90 s para 0,94 e 0,85 s, cerca de 5,5 vezes mais rápido; a geração 1 cai de 5,8 s para 5,1 s, porque inclui os ~4 s de subir os processos. A população final (301 genomas, 4.831 valores entre fitness, pesos e bias) saiu idêntica bit a bit nas execuções do código anterior, do novo com 1 processo, com 12 e com 24. Limitação: a subida dos processos (~4 a 8 s, cada um importando o PyTorch e o matplotlib) se paga uma vez por sessão. Serve N2; condicionado por D2.

---

## 🚫 Descartado

> Nenhum item neste status.
