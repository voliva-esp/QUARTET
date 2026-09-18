"""

    This file contains classical contraction plans that will be included for comparing against the implemented ones

"""

import cotengra as ctg

from typing import Any, List, Tuple, Dict, Optional

"""
    Converts a pairwise contraction path (e.g., `opt_einsum` style) into a nested binary tuple tree representation.

    
    :parameter path: Sequential contraction steps, where each tuple `(i, j)` contains the indices in the 
                     active node list to be contracted next.
    :parameter N: Total number of initial leaf tensors in the network.

    :returns A nested binary tuple representing the contraction tree topology 
             (e.g., `(((0, 1), 2), 3)`), or a single integer if `N == 1`.
"""
def path_to_binary_tree(path: List[Tuple[int, int]], N: int) -> Any:
    # Explicit 'list[Any]' type hint prevents IDE type inference recursion
    active: list[Any] = list(range(N))

    for i, j in path:
        # Sort indices to pop the larger index first, preserving the lower list index
        first, second = min(i, j), max(i, j)

        # Remove contracted nodes from active tracking list
        t_second = active.pop(second)
        t_first = active.pop(first)

        # Append merged binary subtree as a new active node
        active.append((t_first, t_second))

    return active[0]

"""
    Contraction plan that contracts all tensor in an accumulative way using the order in which the tensors are
    set in the array.
    
    :parameter N: number of tensors to contract
    
    :return: A nested tuple representing a linear (left-deep) binary contraction tree for N tensors 
             (e.g., (((0, 1), 2), 3) for N=4).
"""
def build_naive_linear_tree(N: int) -> tuple:
    tree: Any = (0, 1)
    for i in range(2, N):
        tree = (tree, i)
    return tree

"""
    Constructs an optimal binary contraction tree using cotengra's HyperOptimizer and converts it into 
    a nested binary tuple structure.

    :parameter network: List of index signatures corresponding to each tensor in the network.
    :parameter dim_dict: Mapping of index names to their respective dimension size.
    :parameter default_dim: Default size assigned to indices not explicitly present in `dim_dict` (default: 2).
    :parameter max_repeats: Number of hyper-optimization search iterations for cotengra (default: 100).

    :returns A nested binary tuple representing the optimized contraction tree topology 
             (e.g., `(((0, 1), 2), (3, 4))`), or a single integer if `len(network) == 1`.
"""
def build_cotengra_tree(
    network: list,
    dim_dict: Optional[Dict[str, int]] = None,
    default_dim: int = 2,
    max_repeats: int = 100
) -> Any:

    if dim_dict is None:
        dim_dict = {}

    # Convert tensor index signatures into standardized tuple formats
    inputs = [
        tuple(str(i).strip() for i in (t if isinstance(t, (list, tuple, set)) else [t]))
        for t in network
    ]

    # Calculate global index counts to identify external (uncontracted) output indices
    all_counts = {}
    for t in inputs:
        for idx in t:
            all_counts[idx] = all_counts.get(idx, 0) + 1
    output = tuple(idx for idx, count in all_counts.items() if count == 1)

    # Build dimension map for all unique indices present in the network
    all_indices = set(all_counts.keys())
    size_dict = {idx: dim_dict.get(idx, default_dim) for idx in all_indices}

    # Configure cotengra HyperOptimizer targeting FLOP minimization
    opt = ctg.HyperOptimizer(
        minimize="flops",
        max_repeats=max_repeats,
        reconf_opts={},
        progbar=False,
    )

    # Execute hyper-optimization search to discover the contraction path
    tree = opt.search(inputs, output, size_dict)

    # Extract pairwise contraction path and convert to nested binary tree topology
    path = tree.get_path()
    return path_to_binary_tree(path, len(network))
