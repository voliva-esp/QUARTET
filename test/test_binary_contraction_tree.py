import pytest

from source.method import build_binary_contraction_tree
from typing import Any, List

def extract_tree_leaves(node: Any) -> List[Any]:
    """
    Recursively extracts all leaf nodes from a nested tuple binary contraction tree structure.

    Parameters
    ----------
    node : Any
        A leaf node identifier or nested binary tuple node.

    Returns
    -------
    list of Any
        Flattened list of all leaf identifiers present in the tree.
    """
    if not isinstance(node, tuple):
        return [node]
    leaves = []
    for child in node:
        leaves.extend(extract_tree_leaves(child))
    return leaves


def is_binary_tree(node: Any) -> bool:
    """
    Helper function to verify that every internal node in the tree is a strict 2-element tuple.

    Parameters
    ----------
    node : Any
        A leaf node or nested binary tuple node to validate.

    Returns
    -------
    bool
        True if the tree topology is strictly binary; False otherwise.
    """
    if not isinstance(node, tuple):
        return True
    if len(node) != 2:
        return False
    return is_binary_tree(node[0]) and is_binary_tree(node[1])


class TestBuildBinaryContractionTree:
    """
    Unit test suite for validating top-down binary contraction tree construction
    (`build_binary_contraction_tree`).
    """

    def test_single_tensor_boundary_case(self) -> None:
        """
        Verifies the boundary case for a single-tensor network, which should return index 0 directly.
        """
        network = [("a", "b")]
        tree = build_binary_contraction_tree(network)
        assert tree == 0

    def test_two_tensors_boundary_case(self) -> None:
        """
        Verifies the boundary case for a two-tensor network, returning a 2-tuple (0, 1).
        """
        network = [("a", "b"), ("b", "c")]
        tree = build_binary_contraction_tree(network)
        assert tree == (0, 1)

    def test_custom_node_ids_mapping(self) -> None:
        """
        Verifies that passing custom `node_ids` (e.g., [0, 3, 2]) correctly extracts the sub-network
        and maps only those explicit node IDs to the leaves of the tree.
        """
        network = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")]
        custom_ids = [0, 3, 2]

        tree = build_binary_contraction_tree(network, node_ids=custom_ids)

        leaves = extract_tree_leaves(tree)
        assert sorted(leaves) == [0, 2, 3]

    def test_binary_tree_structure_and_completeness(self) -> None:
        """
        Verifies for a 6-tensor cyclic network that:
        1. All original node identifiers (0..N-1) are present in the leaf nodes.
        2. No leaf IDs are duplicated or omitted.
        3. The hierarchical topology forms a strict binary tree (2 children per branch).
        """
        network = [
            ("q0", "q1"),
            ("q1", "q2"),
            ("q2", "q3"),
            ("q3", "q4"),
            ("q4", "q5"),
            ("q5", "q0"),
        ]
        tree = build_binary_contraction_tree(network)

        leaves = extract_tree_leaves(tree)

        # Full leaf coverage and uniqueness
        assert sorted(leaves) == [0, 1, 2, 3, 4, 5]
        assert len(leaves) == len(set(leaves))

        # Valid binary structure assertion
        assert is_binary_tree(tree)

    @pytest.mark.parametrize("network_size", [3, 5, 8])
    def test_parametrized_network_sizes(self, network_size: int) -> None:
        """
        Ensures that the algorithm generates valid and complete binary contraction trees
        across various network sizes.

        Parameters
        ----------
        network_size : int
            Number of tensors in the generated linear sub-network.
        """
        network = [(f"i_{i}", f"i_{i+1}") for i in range(network_size)]
        tree = build_binary_contraction_tree(network)

        leaves = extract_tree_leaves(tree)
        assert sorted(leaves) == list(range(network_size))
        assert is_binary_tree(tree)