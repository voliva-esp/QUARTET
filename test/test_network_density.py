from typing import Any, List, Union
import pytest

from source.utils import compute_network_density

class TestComputeNetworkDensity:
    """
    Unit test suite for validating hypergraph density computations across various
    tensor network topologies, edge cases, and input data formats using `compute_network_density`.
    """

    @pytest.mark.parametrize(
        "sub_network, expected",
        [
            # 1. Base case: Empty network
            ([], 0.0),
            # 2. Base case: Single tensor (no pairwise connections possible)
            ([("a", "b")], 0.0),
            # 3. Completely disconnected network (N=2, 0 connections out of 1 possible)
            ([("a", "b"), ("c", "d")], 0.0),
            # 4. Completely disconnected network (N=3, 0 connections out of 3 possible)
            ([("a",), ("b",), ("c",)], 0.0),
            # 5. Fully connected network (N=2, 1 shared connection out of 1 possible)
            ([("a", "b"), ("b", "c")], 1.0),
            # 6. Fully connected hyperedge network (N=3, all 3 pairs share index 'x')
            ([("a", "x"), ("b", "x"), ("c", "x")], 1.0),
        ],
    )
    def test_boundary_and_extreme_cases(
        self,
        sub_network: List[Any],
        expected: float
    ) -> None:
        """
        Verifies boundary conditions, empty inputs, single-node networks, and
        extreme hypergraph density values (0.0 and 1.0).

        Parameters
        ----------
        sub_network : list
            List of tensor index signatures under test.
        expected : float
            Expected network density calculation output.
        """
        assert compute_network_density(sub_network) == pytest.approx(expected)

    def test_linear_chain_topology(self) -> None:
        """
        Verifies density calculation for a 3-tensor linear chain topology (A - B - C).

        Linear chain topology details:
        - Tensor 0: ('a', 'b')
        - Tensor 1: ('b', 'c')
        - Tensor 2: ('c', 'd')

        Shared pairs: (0, 1) share 'b', (1, 2) share 'c'.
        Total possible pairs for N=3: 3 * 2 / 2 = 3.
        Expected density: 2 / 3 = 0.6666...
        """
        sub_network = [("a", "b"), ("b", "c"), ("c", "d")]
        assert compute_network_density(sub_network) == pytest.approx(2 / 3)

    def test_star_topology(self) -> None:
        """
        Verifies density calculation for a star topology (1 central hub node connected to 3 leaves).

        Star topology details:
        - Tensor 0 (Center Hub): ('x', 'y', 'z')
        - Tensor 1: ('x', 'a')
        - Tensor 2: ('y', 'b')
        - Tensor 3: ('z', 'c')

        Shared pairs: (0, 1), (0, 2), (0, 3).
        Total possible pairs for N=4: 4 * 3 / 2 = 6.
        Expected density: 3 / 6 = 0.5.
        """
        sub_network = [
            ("x", "y", "z"),
            ("x", "a"),
            ("y", "b"),
            ("z", "c"),
        ]
        assert compute_network_density(sub_network) == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "sub_network",
        [
            # Mixed container types: tuple, list, set
            [("a", "b"), ["b", "c"], {"c", "d"}],
            # Whitespace string normalization
            [(" a ", " b "), ("b ", "c"), ("c", " d")],
            # Integer indices automatically stringified without errors
            [(1, 2), (2, 3), (3, 4)],
        ],
    )
    def test_input_normalization_and_formatting(self, sub_network: List[Any]) -> None:
        """
        Verifies robust input normalization handling string whitespace cleaning, integer conversions,
        and heterogeneous container types (tuples, lists, sets).

        Parameters
        ----------
        sub_network : list
            List of heterogeneous tensor index signatures structurally equivalent to a 3-tensor linear chain.
        """
        # All parameterized inputs structurally match a 3-tensor linear chain (expected density = 2/3)
        assert compute_network_density(sub_network) == pytest.approx(2 / 3)

    def test_scalar_tensor_representations(self) -> None:
        """
        Verifies density calculation when individual tensor signatures are supplied as
        scalars rather than container collections.
        """
        sub_network = ["a", "a", "b"]
        # N = 3, max_edges = 3. Shared pairs: (0, 1) share 'a'. Expected density = 1 / 3
        assert compute_network_density(sub_network) == pytest.approx(1 / 3)