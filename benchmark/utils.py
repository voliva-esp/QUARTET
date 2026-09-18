import math
import time

from benchmark.methods import build_naive_linear_tree, build_cotengra_tree
from typing import Any, Dict, Optional, Tuple, Union

from source.method import build_binary_contraction_tree, build_binary_contraction_tree_adap, \
    build_binary_contraction_tree_ea
from source.utils import build_greedy_tree

"""
    Calculates the computational cost (FLOPs) and peak memory footprint for contracting a tensor network along a 
    given binary contraction tree.
    
    :parameter tree: Binary contraction path topology (e.g., `(((0, 1), 2), 3)` or integer leaf).
    :parameter network: List of index signatures corresponding to each tensor in the network.
    :parameter dim_dict: Mapping of index names to their respective dimension size.
    :parameter default_dim: Default size assigned to indices not explicitly present in `dim_dict` (default: 2).
    :returns Dictionary containing:
               - "flops": Total floating-point operations performed.
               - "max_mem": Peak tensor size (element count) across all intermediate steps.
               - "log10_flops": Base-10 logarithm of total FLOPs.
               - "log2_max_mem": Base-2 logarithm of peak memory (log2 memory footprint).
"""
def evaluate_binary_tree(
    tree: Union[Tuple[Any, Any], int],
    network: list,
    dim_dict: Optional[Dict[str, int]] = None,
    default_dim: int = 2
) -> Dict[str, Union[int, float]]:
    if dim_dict is None:
        dim_dict = {}

    # Helper function to look up index dimension sizes
    def get_dim(idx):
        return dim_dict.get(idx, default_dim)

    # Normalize input tensor indices into sets of stripped strings
    parsed = [{str(i).strip() for i in (t if isinstance(t, (list, tuple, set)) else [t])} for t in network]

    all_counts = {}
    for t in parsed:
        for idx in t:
            all_counts[idx] = all_counts.get(idx, 0) + 1

    """
        Recursively evaluates a tree node using post-order traversal.
        
        :parameter node: A node in the contraction tree topology. Can be either an integer representing a leaf 
                         (initial tensor index) or a nested 2-tuple `(left_child, right_child)` representing an 
                         intermediate contraction step.
                         
        :returns tuple with (result_indices, accum_flops, max_memory_step, leaf_nodes_in_subtree)
    """
    def _eval(node: Union[Tuple[Any, Any], int]) -> Tuple[set, int, int, list]:
        # Base case: Leaf node (represents an uncontracted initial tensor)
        if isinstance(node, int):
            indices = parsed[node]
            mem = math.prod(get_dim(idx) for idx in indices) if indices else 1
            return indices, 0, mem, [node]

        # Recursive step: Evaluate left and right subtrees
        left_node, right_node = node
        left_idx, left_flops, left_max_mem, left_leaves = _eval(left_node)
        right_idx, right_flops, right_max_mem, right_leaves = _eval(right_node)

        # Combined indices involved in this pairwise contraction
        union_idx = left_idx | right_idx
        current_leaves = left_leaves + right_leaves

        # Count index occurrences within the current subtree
        subtree_counts = {}
        for leaf in current_leaves:
            for idx in parsed[leaf]:
                subtree_counts[idx] = subtree_counts.get(idx, 0) + 1

        # Determine surviving indices for the output intermediate tensor:
        # Keep index if it's external (global count == 1) OR needed by rest of network outside subtree
        result_idx = {
            idx for idx in union_idx
            if all_counts[idx] == 1 or subtree_counts[idx] < all_counts[idx]
        }

        # Cost metrics for this single contraction step:
        # FLOPs = 2 * product(dimensions of contracted and open indices in the pair)
        step_flops = 2 * math.prod(get_dim(idx) for idx in union_idx) if union_idx else 0

        # Memory footprint of the resulting intermediate tensor
        step_mem = math.prod(get_dim(idx) for idx in result_idx) if result_idx else 1

        # Accumulate total FLOPs and track peak memory requirement
        total_flops = left_flops + right_flops + step_flops
        max_mem = max(left_max_mem, right_max_mem, step_mem)

        return result_idx, total_flops, max_mem, current_leaves

    # Execute recursive evaluation starting from the root
    _, total_flops, max_mem, _ = _eval(tree)
    return {
        "flops": total_flops,
        "max_mem": max_mem,
        "log10_flops": math.log10(total_flops) if total_flops > 0 else 0,
        "log2_max_mem": math.log2(max_mem) if max_mem > 0 else 0
    }


"""
    Compares different tensor network contraction order strategies in terms of total FLOPs, peak memory footprint, 
    and path generation time.

    :parameter network: List of index signatures corresponding to each tensor in the network.
    :parameter dim_dict: Mapping of index names to their respective dimension size.
    :parameter default_dim: Default size assigned to indices not explicitly present in `dim_dict` (default: 2).
    :parameter max_leaves: Maximum number of leaf nodes for subtree search heuristics (default: 4).
    :parameter seed: Random seed for shuffling the initial network order to test reproducibility (default: 31).
"""
def compare_contraction_plans(
    network: list,
    dim_dict: Optional[Dict[str, int]] = None,
    default_dim: int = 2,
    max_leaves: int = 4,
    seed: int = 31
) -> None:
    import random
    rng = random.Random(seed)
    rng.shuffle(network)
    N = len(network)
    results = {}

    # -------------------- Naive --------------------
    t0 = time.perf_counter()
    naive_tree = build_naive_linear_tree(N)
    t_naive = time.perf_counter() - t0
    m_naive = evaluate_binary_tree(naive_tree, network, dim_dict, default_dim)
    results["Linear Naive"] = {**m_naive, "time": t_naive}

    # -------------------- Greedy --------------------
    t0 = time.perf_counter()
    greedy_tree = build_greedy_tree(network, dim_dict, default_dim)
    t_greedy = time.perf_counter() - t0
    m_greedy = evaluate_binary_tree(greedy_tree, network, dim_dict, default_dim)
    results["Greedy (Classic)"] = {**m_greedy, "time": t_greedy}

    # ---------------------- QUBO ----------------------
    t0 = time.perf_counter()
    qubo_tree = build_binary_contraction_tree(network)
    t_qubo = time.perf_counter() - t0
    m_qubo = evaluate_binary_tree(qubo_tree, network, dim_dict, default_dim)
    results["QUBO (Original)"] = {**m_qubo, "time": t_qubo}

    # ---------------------- Cotengra ----------------------
    t0 = time.perf_counter()
    ctg_tree = build_cotengra_tree(network, dim_dict, default_dim)
    t_ctg = time.perf_counter() - t0
    m_ctg = evaluate_binary_tree(ctg_tree, network, dim_dict, default_dim)
    results["cotengra (HyperOpt)"] = {**m_ctg, "time": t_ctg}

    # ------------------- QUBO - Adap + EA -------------------
    t0 = time.perf_counter()
    base_threshold = max(min(6, N), N // 3)
    qubo_tree = build_binary_contraction_tree_adap(network, base_threshold=base_threshold)
    t_qubo = time.perf_counter() - t0
    m_qubo = evaluate_binary_tree(qubo_tree, network, dim_dict, default_dim)
    results["QUBO (EA + Adap)"] = {**m_qubo, "time": t_qubo}

    # ---------------------- QUBO - EA ----------------------
    t0 = time.perf_counter()
    base_threshold = max(min(6, N), N // 3)
    qubo_tree = build_binary_contraction_tree_ea(network, base_threshold=base_threshold)
    t_qubo = time.perf_counter() - t0
    m_qubo = evaluate_binary_tree(qubo_tree, network, dim_dict, default_dim)
    results["QUBO (EA)"] = {**m_qubo, "time": t_qubo}

    # -------------------- Print Results --------------------
    print(f"\n{'=' * 78}")
    print(f"{'Method':<28} | {'FLOPs (log10)':<14} | {'Max Mem (log2)':<14} | {'Time (s)':<10}")
    print(f"{'-' * 78}")
    for method, res in results.items():
        print(f"{method:<28} | {res['log10_flops']:<14.2f} | {res['log2_max_mem']:<14.2f} | {res['time']:<10.4f}")
    print(f"{'=' * 78}\n")