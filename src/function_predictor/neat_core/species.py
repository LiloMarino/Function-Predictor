"""Especiação do neat-python com as distâncias calculadas em lote pelo numpy.

`FastSpeciesSet` divide a população em espécies com o mesmo algoritmo do
`neat.DefaultSpeciesSet` e chega às mesmas espécies, com os mesmos membros na
mesma ordem: a distância entre dois genomas sai das mesmas operações de ponto
flutuante, na mesma ordem, só que de um representante contra a população
inteira de uma vez. No neat-python, cada distância é uma chamada em Python, e
uma geração compara cada representante com cada genoma duas vezes (achar o
novo representante de cada espécie e depois encaixar o resto): com 10.000
genomas e 360 espécies, são uns 7 milhões de chamadas.

O cache de distâncias do neat-python guarda a distância de A até B também como
a de B até A, e a soma das distâncias dos genes segue a ordem dos genes do
primeiro genoma, então as duas nem sempre são iguais bit a bit. Para dar o mesmo
resultado, uma comparação que o neat-python responderia pelo cache no sentido
inverso usa aqui o valor calculado naquele sentido.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import neat
import numpy as np
from neat.species import Species


@dataclass(slots=True)
class _GeneColumn:
    """Os genes de mesma chave na população: em que genomas aparecem e os atributos de cada um."""

    positions: list[int] = field(default_factory=list)
    values: list[tuple[Any, ...]] = field(default_factory=list)


class _PopulationGenes:
    """Os genes da população indexados por chave, para medir distâncias contra todos os genomas de uma vez.

    A posição de um genoma é a dele na lista de chaves em ordem crescente, a ordem
    em que a especiação percorre a população.
    """

    def __init__(self, genomes: list[neat.DefaultGenome], genome_config: Any) -> None:
        self.size = len(genomes)
        self.disjoint_coefficient = genome_config.compatibility_disjoint_coefficient
        self.weight_coefficient = genome_config.compatibility_weight_coefficient
        self._codes: dict[str, int] = {}
        self.node_counts = np.array([len(g.nodes) for g in genomes], dtype=np.int64)
        self.connection_counts = np.array([len(g.connections) for g in genomes], dtype=np.int64)

        node_columns: dict[int, _GeneColumn] = {}
        connection_columns: dict[tuple[int, int], _GeneColumn] = {}
        for position, genome in enumerate(genomes):
            for key, node in genome.nodes.items():
                column = node_columns.get(key)
                if column is None:
                    column = node_columns[key] = _GeneColumn()
                column.positions.append(position)
                column.values.append(
                    (
                        node.bias,
                        node.response,
                        node.time_constant,
                        self.code(node.activation),
                        self.code(node.aggregation),
                    )
                )
            for key, connection in genome.connections.items():
                column = connection_columns.get(key)
                if column is None:
                    column = connection_columns[key] = _GeneColumn()
                column.positions.append(position)
                column.values.append((connection.weight, connection.enabled))

        self.nodes = {key: self._node_arrays(column) for key, column in node_columns.items()}
        self.connections = {
            key: self._connection_arrays(column) for key, column in connection_columns.items()
        }

    def code(self, name: str) -> int:
        """Um número para cada nome de ativação ou agregação, para comparar em lote."""
        return self._codes.setdefault(name, len(self._codes))

    @staticmethod
    def _node_arrays(column: _GeneColumn) -> tuple[np.ndarray, ...]:
        bias, response, time_constant, activation, aggregation = zip(*column.values)
        return (
            np.array(column.positions, dtype=np.int64),
            np.array(bias, dtype=np.float64),
            np.array(response, dtype=np.float64),
            np.array(time_constant, dtype=np.float64),
            np.array(activation, dtype=np.int64),
            np.array(aggregation, dtype=np.int64),
        )

    @staticmethod
    def _connection_arrays(column: _GeneColumn) -> tuple[np.ndarray, ...]:
        weight, enabled = zip(*column.values)
        return (
            np.array(column.positions, dtype=np.int64),
            np.array(weight, dtype=np.float64),
            np.array(enabled, dtype=bool),
        )

    def distances_from(self, genome: neat.DefaultGenome) -> np.ndarray:
        """`genome.distance(outro, config)` para cada genoma da população, na ordem das posições.

        Repete as contas do `DefaultGenome.distance` e da `distance` dos genes:
        a soma das distâncias dos genes em comum segue a ordem dos genes de
        `genome`, e cada parcela é calculada na mesma ordem de operações.
        """
        weight_coefficient = self.weight_coefficient

        node_sum = np.zeros(self.size)
        node_common = np.zeros(self.size, dtype=np.int64)
        for key, node in genome.nodes.items():
            arrays = self.nodes.get(key)
            if arrays is None:
                continue
            positions, bias, response, time_constant, activation, aggregation = arrays
            gene = np.abs(node.bias - bias) + np.abs(node.response - response)
            gene = gene + np.abs(node.time_constant - time_constant)
            # Somar 0,0 onde a função é a mesma não muda a parcela, que nunca é negativa.
            gene = gene + (activation != self.code(node.activation))
            gene = gene + (aggregation != self.code(node.aggregation))
            gene = gene * weight_coefficient
            node_sum[positions] += gene
            node_common[positions] += 1

        connection_sum = np.zeros(self.size)
        connection_common = np.zeros(self.size, dtype=np.int64)
        for key, connection in genome.connections.items():
            arrays = self.connections.get(key)
            if arrays is None:
                continue
            positions, weight, enabled = arrays
            gene = np.abs(connection.weight - weight)
            gene = gene + (enabled != connection.enabled)
            gene = gene * weight_coefficient
            connection_sum[positions] += gene
            connection_common[positions] += 1

        node_distance = self._component(len(genome.nodes), self.node_counts, node_sum, node_common)
        connection_distance = self._component(
            len(genome.connections), self.connection_counts, connection_sum, connection_common
        )
        return node_distance + connection_distance

    def _component(
        self, own_count: int, counts: np.ndarray, gene_sum: np.ndarray, common: np.ndarray
    ) -> np.ndarray:
        """A parte dos nós ou das conexões: genes em comum, genes de um só e a divisão pelo maior genoma."""
        disjoint = (counts - common) + (own_count - common)
        largest = np.maximum(counts, own_count)
        with np.errstate(divide="ignore", invalid="ignore"):
            component = (gene_sum + self.disjoint_coefficient * disjoint) / largest
        # Dois genomas sem nenhum gene desse tipo: o neat-python pula a parte e ela vale 0.
        return np.where(largest > 0, component, 0.0)


class FastSpeciesSet(neat.DefaultSpeciesSet):
    """O `DefaultSpeciesSet` com as distâncias de cada representante contra a população calculadas em lote."""

    def speciate(self, config, population, generation):
        assert isinstance(population, dict)
        threshold = self.species_set_config.compatibility_threshold

        keys = sorted(population)
        position_of = {key: position for position, key in enumerate(keys)}
        genes = _PopulationGenes([population[key] for key in keys], config.genome_config)
        size = len(keys)

        # Distâncias já calculadas a partir de um genoma da população, para a
        # comparação no sentido inverso: a linha e onde ela foi calculada.
        rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        # Os valores que o cache do neat-python guardaria, com o peso de cada um
        # (2 quando ele guarda os dois sentidos, 1 para um genoma contra ele mesmo),
        # para a linha de distância média e desvio-padrão do console.
        cached: list[np.ndarray] = []
        cached_weights: list[np.ndarray] = []

        unspeciated = np.ones(size, dtype=bool)
        new_representatives: dict[int, int] = {}
        new_members: dict[int, list[int]] = {}
        for sid in sorted(self.species):
            representative = self.species[sid].representative
            row = genes.distances_from(representative)
            requested = unspeciated.copy()
            computed = requested.copy()
            # Um representante antigo que segue na população (um elite) pode já ter
            # sido medido a partir de outro genoma: o cache responde no sentido
            # em que a distância foi calculada.
            own_position = position_of.get(representative.key)
            if own_position is not None:
                for other_key, (other_row, other_computed) in rows.items():
                    other_position = position_of[other_key]
                    if requested[other_position] and other_computed[own_position]:
                        row[other_position] = other_row[own_position]
                        computed[other_position] = False
                rows[representative.key] = (row, computed)
            weights = np.full(size, 2, dtype=np.int64)
            if own_position is not None:
                weights[own_position] = 1
            cached.append(row[computed])
            cached_weights.append(weights[computed])

            # O novo representante é o genoma mais próximo do atual; no empate, o de menor chave.
            new_position = int(np.argmin(np.where(requested, row, np.inf)))
            new_key = keys[new_position]
            new_representatives[sid] = new_key
            new_members[sid] = [new_key]
            unspeciated[new_position] = False

        self._place_unspeciated(
            genes, keys, position_of, unspeciated, threshold, new_representatives, new_members,
            rows, cached, cached_weights, population,
        )
        self._update_species(population, generation, new_representatives, new_members)

        if len(population) > 1:
            values = np.concatenate(cached) if cached else np.zeros(0)
            weights = np.concatenate(cached_weights) if cached_weights else np.zeros(0, dtype=np.int64)
            total = weights.sum()
            mean = float(np.sum(values * weights) / total)
            stdev = float(np.sqrt(np.sum(weights * (values - mean) ** 2) / total))
            self.reporters.info(f"Mean genetic distance {mean:.3f}, standard deviation {stdev:.3f}")

    def _place_unspeciated(
        self, genes, keys, position_of, unspeciated, threshold, new_representatives, new_members,
        rows, cached, cached_weights, population,
    ) -> None:
        """Encaixa os genomas restantes, em ordem de chave, na espécie de representante mais próximo abaixo do limiar."""
        size = len(keys)
        capacity = max(16, 2 * len(new_representatives))
        matrix = np.empty((capacity, size))
        # Até que posição cada representante já foi comparado: a linha de um
        # representante criado no meio do caminho só vale dali em diante.
        first_position: list[int] = []
        sids: list[int] = []
        for sid, key in new_representatives.items():
            matrix[len(sids)] = self._row_against(genes, population[key], key, position_of, rows)
            sids.append(sid)
            first_position.append(0)

        remaining = np.flatnonzero(unspeciated)
        # Genomas da população que já mediram distâncias a partir de si: a
        # comparação com eles volta pelo cache no sentido em que foi calculada.
        reverse = {position_of[key]: value for key, value in rows.items()}
        for position in remaining.tolist():
            count = len(sids)
            column = matrix[:count, position]
            if position in reverse:
                column = self._reverse_column(column, position, sids, new_representatives, position_of, reverse)
            candidates = column < threshold
            if candidates.any():
                index = int(np.argmin(np.where(candidates, column, np.inf)))
                new_members[sids[index]].append(keys[position])
            else:
                assert self.indexer is not None
                sid = next(self.indexer)
                key = keys[position]
                new_representatives[sid] = key
                new_members[sid] = [key]
                if count == matrix.shape[0]:
                    matrix = np.concatenate([matrix, np.empty_like(matrix)])
                matrix[count] = genes.distances_from(population[key])
                sids.append(sid)
                first_position.append(position + 1)

        self._record_placement_cache(
            matrix, sids, first_position, remaining, new_representatives, position_of, rows,
            cached, cached_weights,
        )

    @staticmethod
    def _row_against(genes, genome, key, position_of, rows) -> np.ndarray:
        row, _ = rows.get(key, (None, None))
        return genes.distances_from(genome) if row is None else row

    @staticmethod
    def _reverse_column(column, position, sids, new_representatives, position_of, reverse) -> np.ndarray:
        other_row, other_computed = reverse[position]
        column = column.copy()
        for index, sid in enumerate(sids):
            rep_position = position_of[new_representatives[sid]]
            if other_computed[rep_position]:
                column[index] = other_row[rep_position]
        return column

    @staticmethod
    def _record_placement_cache(
        matrix, sids, first_position, remaining, new_representatives, position_of, rows,
        cached, cached_weights,
    ) -> None:
        """Os valores que a segunda etapa acrescenta ao cache do neat-python, para a média do console.

        Fica de fora a comparação que o cache já tinha: a que a primeira etapa
        fez a partir do mesmo representante, ou a partir do genoma comparado.
        """
        reverse = [(position_of[key], computed) for key, (_, computed) in rows.items()]
        for index, sid in enumerate(sids):
            key = new_representatives[sid]
            positions = remaining[remaining >= first_position[index]]
            if positions.size == 0:
                continue
            fresh = np.ones(positions.size, dtype=bool)
            own = rows.get(key)
            if own is not None:
                fresh &= ~own[1][positions]
            rep_position = position_of[key]
            for other_position, other_computed in reverse:
                if other_computed[rep_position]:
                    fresh &= positions != other_position
            values = matrix[index, positions][fresh]
            cached.append(values)
            cached_weights.append(np.full(values.size, 2, dtype=np.int64))

    def _update_species(self, population, generation, new_representatives, new_members) -> None:
        self.genome_to_species = {}
        for sid in sorted(new_representatives):
            rid = new_representatives[sid]
            species = self.species.get(sid)
            if species is None:
                species = Species(sid, generation)
                self.species[sid] = species
            members = new_members[sid]
            for gid in members:
                self.genome_to_species[gid] = sid
            species.update(population[rid], {gid: population[gid] for gid in members})
