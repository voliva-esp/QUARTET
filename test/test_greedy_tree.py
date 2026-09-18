import pytest

from source.utils import build_greedy_tree
from typing import Any, List

def extract_tree_leaves(node: Any) -> List[int]:
    """
    Recursively extracts all leaf nodes (original tensor indices) from a binary contraction tree.

    Parameters
    ----------
    node : int or tuple or Any
        A leaf integer index or a nested binary tree tuple.

    Returns
    -------
    list of int
        Flattens and returns a list of all leaf integer indices contained in the tree.
    """
    if isinstance(node, int):
        return [node]
    return extract_tree_leaves(node[0]) + extract_tree_leaves(node[1])


class TestBuildGreedyTree:
    """
    Unit test suite for validating the greedy binary contraction tree construction
    algorithm (`build_greedy_tree`).
    """

    def test_single_tensor_boundary_case(self) -> None:
        """
        Verifies the boundary case for a single-tensor network, which should return index 0 directly.
        """
        network = [("a", "b")]
        tree = build_greedy_tree(network)
        assert tree == 0

    def test_two_tensors_boundary_case(self) -> None:
        """
        Verifies the boundary case for a two-tensor network, returning a tuple (0, 1).
        """
        network = [("a", "b"), ("b", "c")]
        tree = build_greedy_tree(network)
        assert tree == (0, 1)

    def test_outer_product_penalization(self) -> None:
        """
        Verifies that the greedy heuristic penalizes outer products and prioritizes contracting connected pairs.

        Network setup:
        - Tensor 0: ('a', 'b')
        - Tensor 1: ('x', 'y') -> Disconnected from 0 and 2
        - Tensor 2: ('b', 'c') -> Shares 'b' with Tensor 0

        The algorithm must contract (0, 2) first before contracting with Tensor 1.
        """
        network = [("a", "b"), ("x", "y"), ("b", "c")]
        tree = build_greedy_tree(network)

        # Resulting tree should group (0, 2) first
        assert tree == (1, (0, 2))

    def test_custom_dimension_dictionary(self) -> None:
        """
        Verifies that passing a custom `dim_dict` influences greedy contraction decisions based on FLOP costs.

        Chain topology: T0('a', 'b') - T1('b', 'c') - T2('c', 'd')

        If dim('b') = 1000 and dim('c') = 2, contracting (0, 1) eliminates 'b' early and drastically
        reduces cost compared to eliminating 'c' first. The algorithm should favor contracting (0, 1) first.
        """
        network = [("a", "b"), ("b", "c"), ("c", "d")]
        dim_dict = {"b": 1000, "c": 2}

        tree = build_greedy_tree(network, dim_dict=dim_dict)
        assert tree == (2, (0, 1))

    def test_hyperedge_tracking_three_way_sharing(self) -> None:
        """
        Verifies hyperedge index tracking when an index is shared across more than 2 tensors.

        Three tensors share index 'x'. When contracting the first pair, index 'x' must remain active
        because the third tensor still requires it.
        """
        network = [("a", "x"), ("b", "x"), ("c", "x")]
        tree = build_greedy_tree(network)

        # Should yield a valid 3-leaf binary tree
        leaves = extract_tree_leaves(tree)
        assert sorted(leaves) == [0, 1, 2]
        assert len(leaves) == 3

    @pytest.mark.parametrize(
        "network",
        [
            # Heterogeneous containers and whitespace normalization
            [(" a ", " b "), ["b", "c"], {"c", " d"}],
            # Integer index representations
            [(1, 2), (2, 3), (3, 4)],
            # Scalar element representations
            ["a", "a", "b"],
        ],
    )
    def test_input_normalization_and_formatting(self, network: List[Any]) -> None:
        """
        Verifies robustness against various input container formats, whitespace, and index types.

        Parameters
        ----------
        network : list
            List of heterogeneous tensor signatures under test.
        """
        tree = build_greedy_tree(network)
        leaves = extract_tree_leaves(tree)
        assert sorted(leaves) == list(range(len(network)))

    def test_tree_integrity_for_larger_network(self) -> None:
        """
        Verifies tree integrity on a 6-tensor cyclic network, ensuring a complete binary tree
        containing every original tensor index (0..N-1) exactly once.
        """
        # Sample 6-tensor ring topology
        network = [
            ("q0", "q1"),
            ("q1", "q2"),
            ("q2", "q3"),
            ("q3", "q4"),
            ("q4", "q5"),
            ("q5", "q0"),
        ]
        tree = build_greedy_tree(network)

        leaves = extract_tree_leaves(tree)
        assert len(leaves) == 6
        assert set(leaves) == {0, 1, 2, 3, 4, 5}