import pytest

from source.method import solve_min_cut_partition


class TestSolveMinCutPartition:
    """
    Unit test suite for validating the QUBO/BQM min-cut graph partitioning algorithm
    (`solve_min_cut_partition`).
    """

    def test_base_cases(self) -> None:
        """
        Verifies boundary conditions for empty networks and single-tensor networks,
        ensuring predictable base partition outputs.
        """
        # Empty network case
        part0, part1 = solve_min_cut_partition([])
        assert part0 == []
        assert part1 == []

        # Single-tensor network case
        part0, part1 = solve_min_cut_partition([("a", "b")])
        assert part0 == [0]
        assert part1 == []

    @pytest.mark.parametrize("num_tensors", [2, 4, 7, 10])
    def test_partition_invariants(self, num_tensors: int) -> None:
        """
        Verifies core mathematical invariants for valid network bisections with N >= 2:
        1. Exhaustive coverage: every tensor index in range [0..N-1] is assigned.
        2. Disjoint sets: no tensor index belongs to both partitions simultaneously.
        3. Non-emptiness: fallbacks or size balance penalties prevent empty partitions.

        Parameters
        ----------
        num_tensors : int
            Total number of tensors in the synthetic linear sub-network.
        """
        sub_network = [(f"i_{i}", f"i_{i+1}") for i in range(num_tensors)]
        part0, part1 = solve_min_cut_partition(sub_network)

        all_assigned = set(part0) | set(part1)

        # 1. Complete coverage
        assert all_assigned == set(range(num_tensors))

        # 2. Disjoint sets
        assert set(part0).isdisjoint(set(part1))

        # 3. Non-empty partitions
        assert len(part0) > 0
        assert len(part1) > 0

    def test_disconnected_clusters_natural_cut(self) -> None:
        """
        Verifies that the BQM/QUBO formulation correctly identifies zero-cost natural
        cuts between two completely disconnected graph clusters.

        Cluster 1: Tensors 0 and 1 connected by index 'x'
        Cluster 2: Tensors 2 and 3 connected by index 'y'

        Optimal expected cut: {0, 1} in one partition and {2, 3} in the other.
        """
        sub_network = [
            ("x", "a"),  # Tensor 0 (Cluster 1)
            ("x", "b"),  # Tensor 1 (Cluster 1)
            ("y", "c"),  # Tensor 2 (Cluster 2)
            ("y", "d"),  # Tensor 3 (Cluster 2)
        ]
        part0, part1 = solve_min_cut_partition(
            sub_network, lambda_cut=2.0, lambda_balance=1.0
        )

        s0, s1 = set(part0), set(part1)

        # Symmetric QUBO outcomes accept either permutation of the partition assignment
        assert s0 == {0, 1} or s1 == {0, 1}
        assert s0 == {2, 3} or s1 == {2, 3}

    def test_fallback_prevents_empty_partitions(self) -> None:
        """
        Verifies that when given a network where no tensors share indices,
        the balance penalty or fallback logic guarantees non-empty partitions.
        """
        sub_network = [("a",), ("b",), ("c",), ("d",)]
        part0, part1 = solve_min_cut_partition(
            sub_network, lambda_cut=0.0, lambda_balance=1.0
        )

        assert len(part0) > 0
        assert len(part1) > 0
        assert len(part0) + len(part1) == 4

    def test_partition_indices_are_relative(self) -> None:
        """
        Ensures that `solve_min_cut_partition` always returns relative integer
        indices in range [0..N-1] based strictly on the input sub-network length.
        """
        sub_network = [("q0", "q1"), ("q1", "q2"), ("q2", "q3")]
        part0, part1 = solve_min_cut_partition(sub_network)

        all_indices = sorted(part0 + part1)
        assert all_indices == [0, 1, 2]