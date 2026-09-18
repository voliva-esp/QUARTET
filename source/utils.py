"""

    This files contains auxiliary functions that are needed for the implementation of the contraction plans

"""

import math

from typing import Any, Dict, Optional


"""
    Constructs a binary contraction tree using a classic greedy heuristic that minimizes computational cost (FLOPs) 
    and prioritizes contracting shared indices.

    :parameter network: List of index signatures corresponding to each tensor in the network.
    :parameter dim_dict: Mapping of index names to their respective dimension size.
    :parameter default_dim: Default size assigned to indices not explicitly present in `dim_dict` (default: 2).

    :returns A nested tuple representing the greedy binary contraction path topology (e.g., `((0, 1), (2, 3))`),
             or a single integer if the network contains only one tensor.
"""
def build_greedy_tree(
    network: list,
    dim_dict: Optional[Dict[str, int]] = None,
    default_dim: int = 2
) -> Any:
    if dim_dict is None:
        dim_dict = {}

    # Helper function to look up index dimension sizes
    def get_dim(idx):
        return dim_dict.get(idx, default_dim)

    # Normalize input tensor indices into sets of stripped strings
    parsed = [{str(i).strip() for i in (t if isinstance(t, (list, tuple, set)) else [t])} for t in network]

    # Global index frequency counter to identify open (external) vs. bound (internal) indices
    global_counts = {}
    for t in parsed:
        for idx in t:
            global_counts[idx] = global_counts.get(idx, 0) + 1

    # Explicit 'list[Any]' type hint prevents IDE type inference engine from infinitely recursing
    active_nodes: list[Any] = list(range(len(network)))
    node_indices: dict[Any, set[str]] = {i: set(parsed[i]) for i in active_nodes}

    # Iteratively contract the best pair of tensors until only the root node remains
    while len(active_nodes) > 1:
        best_pair = None
        min_cost = float('inf')

        # Exhaustively evaluate all active node pairs to find the cheapest contraction step
        for i in range(len(active_nodes)):
            for j in range(i + 1, len(active_nodes)):
                n1, n2 = active_nodes[i], active_nodes[j]
                s1, s2 = node_indices[n1], node_indices[n2]

                shared = s1 & s2
                union = s1 | s2

                # FLOP calculation for contracting this pair
                flops = 2 * math.prod(get_dim(idx) for idx in union)

                # Heavily penalize outer products (pairs sharing no indices)
                if not shared:
                    cost = flops * 1e6
                else:
                    # Favor contractions that eliminate larger total dimensions
                    removed_dim = math.prod(get_dim(idx) for idx in shared)
                    cost = flops / removed_dim

                if cost < min_cost:
                    min_cost = cost
                    best_pair = (n1, n2)

        # Fallback to contracting the first two active nodes if no optimal pair was selected
        if best_pair is None:
            best_pair = (active_nodes[0], active_nodes[1])

        n1, n2 = best_pair
        new_node = (n1, n2)

        # Hypergraph tracking: determine surviving indices for the new intermediate node
        union_set = node_indices[n1] | node_indices[n2]

        # Count index occurrences in all remaining uncontracted active nodes
        other_counts = {}
        for node in active_nodes:
            if node != n1 and node != n2:
                for idx in node_indices[node]:
                    other_counts[idx] = other_counts.get(idx, 0) + 1

        # Keep an index if it's external (global count == 1) or needed by remaining active nodes
        new_indices = {
            idx for idx in union_set
            if global_counts[idx] == 1 or other_counts.get(idx, 0) > 0
        }

        # Update tracking structures and active node list
        node_indices[new_node] = new_indices
        active_nodes.remove(n1)
        active_nodes.remove(n2)
        active_nodes.append(new_node)

    return active_nodes[0]

"""
    Calculates the density of a tensor network hypergraph based on the fraction of tensor pairs that share at least 
    one index.

    :parameter sub_network: List of index signatures corresponding to each tensor in the network.

    :returns Network density ratio between 0.0 (no connected pairs) and 1.0 (fully connected).
    """
def compute_network_density(sub_network: list) -> float:
    N = len(sub_network)

    # Base case: networks with 0 or 1 tensor have no connections or density
    if N <= 1:
        return 0.0

    shared_pairs = set()
    # Normalize tensor index signatures into sets of clean strings
    parsed = [
        {str(idx).strip() for idx in (t if isinstance(t, (list, tuple, set)) else [t])}
        for t in sub_network
    ]

    # Identify all pairs of tensors that share at least one index
    for i in range(N):
        for j in range(i + 1, N):
            if parsed[i] & parsed[j]:
                shared_pairs.add((i, j))

    # Calculate maximum possible pairwise connections in a graph of size N
    max_edges = N * (N - 1) / 2.0
    return len(shared_pairs) / max_edges if max_edges > 0 else 0.0
