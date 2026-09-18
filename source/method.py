import dimod
import neal

from source.utils import compute_network_density, build_greedy_tree
from typing import Any, List, Optional, Tuple, Union

"""
    Partitions a sub-network into two groups by formulating and solving a Binary Quadratic Model (BQM / QUBO) 
    using simulated annealing. The QUBO balances two competing objectives:
          1. Min-cut: Minimizing the number of shared indices (hyperedges) cut across partitions.
          2. Balance: Encouraging both partitions to have roughly equal numbers of tensors.

    :parameter sub_network: List of index signatures for the sub-network tensors to be partitioned.
    :parameter lambda_cut: Penalty weight for cutting hyperedges across partitions (default: 1.0).
    :parameter lambda_balance: Penalty weight for size imbalance between partitions (default: 2.0).

    :returns A pair `(part0, part1)` containing the relative integer indices of tensors assigned to the first and 
             second partition, respectively.
"""
def solve_min_cut_partition(
    sub_network: list,
    lambda_cut: float = 1.0,
    lambda_balance: float = 2.0
) -> Tuple[List[int], List[int]]:
    N = len(sub_network)

    # Base case: empty or single-element sub-network requires no partition
    if N <= 1:
        return list(range(N)), []

    parsed = [set(t) for t in sub_network]
    all_indices = set().union(*parsed)

    # Initialize QUBO linear (h) and quadratic (J) terms
    h = {i: 0.0 for i in range(N)}
    J = {}

    # Cut minimization via clique expansion of hyperedges (shared indices)
    for idx in all_indices:
        members = [i for i, t_set in enumerate(parsed) if idx in t_set]
        k = len(members)
        if k >= 2:
            w = lambda_cut / (k - 1)
            for m1 in range(k):
                for m2 in range(m1 + 1, k):
                    i, j = members[m1], members[m2]
                    h[i] += w
                    h[j] += w
                    pair = tuple(sorted((i, j)))
                    J[pair] = J.get(pair, 0.0) - 2.0 * w

    # Partition size balance penalty
    for i in range(N):
        h[i] += lambda_balance * (1 - N)
        for j in range(i + 1, N):
            pair = (i, j)
            J[pair] = J.get(pair, 0.0) + 2.0 * lambda_balance

    # Construct BQM and solve using Simulated Annealing
    bqm = dimod.BinaryQuadraticModel(h, J, 0.0, dimod.BINARY)
    sampler = neal.SimulatedAnnealingSampler()
    response = sampler.sample(bqm, num_reads=50)
    best = response.first.sample

    part0 = [i for i in range(N) if best[i] == 0]
    part1 = [i for i in range(N) if best[i] == 1]

    # Fallback: if annealing yields an empty partition, split down the middle
    if not part0 or not part1:
        mid = N // 2
        part0, part1 = list(range(mid)), list(range(mid, N))

    return part0, part1


"""
    Recursively constructs a binary contraction tree by top-down min-cut bisection partitioning on a tensor network.

    :parameter network: List of index signatures corresponding to each tensor in the network.
    :parameter node_ids: Subset of tensor indices to partition at the current recursion level. Defaults to `None`, 
                         which initializes tracking for all tensors (`0` to `N-1`).

    :returns A nested binary tuple representing the contraction tree topology 
             (e.g., `(((0, 1), 2), (3, 4))`), or a single node identifier if `N == 1`.
"""
def build_binary_contraction_tree(
    network: list,
    node_ids: Optional[List[Any]] = None
) -> Any:
    # Initialize node IDs to map original tensor positions in the network
    if node_ids is None:
        node_ids = list(range(len(network)))

    N = len(node_ids)

    # Base cases: single tensor or a pair of tensors
    if N == 1:
        return node_ids[0]
    if N == 2:
        return (node_ids[0], node_ids[1])

    # Extract sub-network tensor signatures for the current node subset
    sub_network = [network[i] for i in node_ids]

    # Bisect sub-network into two partitions via min-cut QUBO optimization
    part0_rel, part1_rel = solve_min_cut_partition(sub_network)

    # Map relative sub-network indices back to original absolute node IDs
    part0_abs = [node_ids[i] for i in part0_rel]
    part1_abs = [node_ids[i] for i in part1_rel]

    # Recursively build left and right binary subtrees
    left_tree = build_binary_contraction_tree(network, node_ids=part0_abs)
    right_tree = build_binary_contraction_tree(network, node_ids=part1_abs)

    return left_tree, right_tree

"""
    Partitions a sub-network into two groups using an adaptive Binary Quadratic Model (BQM) formulation 
    solved via simulated annealing. Dynamically adjusts the size balance penalty based on hypergraph connectivity
    density. This enables asymmetric partitioning ("peeling") in dense tensor networks (e.g., QFT, QAOA, or 
    All-to-All topologies) while maintaining balanced splits in sparse networks.

    :parameter sub_network: List of index signatures corresponding to each tensor in the sub-network.
    :parameter lambda_cut: Penalty weight for cutting hyperedges across partitions (default: 1.0).
    :parameter base_balance: Baseline weight penalty for partition size imbalance (default: 0.1).
    :parameter num_reads: Number of annealing runs/samples to execute (default: 100).

    :returns A tuple `(part0, part1)` containing relative integer node indices assigned to the first (-1 SPIN state) 
             and second (+1 SPIN state) partition, respectively.
    """
def solve_adaptive_min_cut_partition(
    sub_network: list,
    lambda_cut: float = 1.0,
    base_balance: float = 0.1,
    num_reads: int = 100
) -> Tuple[List[int], List[int]]:
    N = len(sub_network)

    # Base cases for small sub-networks requiring no partitioning
    if N <= 1:
        return [0], []
    if N == 2:
        return [0], [1]

    # Normalize tensor index signatures into sets
    parsed = [
        {str(idx).strip() for idx in (t if isinstance(t, (list, tuple, set)) else [t])}
        for t in sub_network
    ]

    # Construct hyperedge map (which tensor nodes share each index)
    index_ten_map = {}
    for node_idx, tensor_indices in enumerate(parsed):
        for idx in tensor_indices:
            index_ten_map.setdefault(idx, set()).add(node_idx)

    # Dynamically adjust balance penalty based on hypergraph density
    density = compute_network_density(sub_network)
    if density > 0.25:

        # In dense networks (e.g., QFT/QAOA), reduce balance weight to enable asymmetric cuts
        adaptive_balance = base_balance * (1.0 - density) ** 2
        adaptive_balance = max(adaptive_balance, 0.005)
    else:
        adaptive_balance = base_balance

    # Initialize BQM formulation using SPIN variables {-1, +1}
    bqm = dimod.BinaryQuadraticModel(dimod.Vartype.SPIN)

    for i in range(N):
        bqm.add_variable(i, 0.0)

    # Hyperedge Min-Cut term (weighted by degree k)
    for idx, nodes in index_ten_map.items():
        k = len(nodes)
        if k >= 2:
            node_list = list(nodes)
            weight = lambda_cut / (k - 1)
            for i in range(len(node_list)):
                for j in range(i + 1, len(node_list)):
                    u, v = node_list[i], node_list[j]
                    # Encourages nodes u and v to remain in the same partition
                    bqm.add_interaction(u, v, -weight / 2.0)

    # Adaptive balance term: penalizes partition size mismatch via lambda_balance * (sum s_i)^2
    for i in range(N):
        for j in range(i + 1, N):
            bqm.add_interaction(i, j, 2.0 * adaptive_balance)

    # Perform Simulated Annealing sampling
    sampler = neal.SimulatedAnnealingSampler()
    response = sampler.sample(bqm, num_reads=num_reads)
    best_sample = response.first.sample

    part0 = [i for i in range(N) if best_sample[i] == -1]
    part1 = [i for i in range(N) if best_sample[i] == 1]

    # Fallback: if annealing yields an empty partition, split down the middle
    if not part0 or not part1:
        part0 = list(range(N // 2))
        part1 = list(range(N // 2, N))

    return part0, part1

"""
    Recursively constructs a binary contraction tree using top-down adaptive QUBO min-cut partitioning combined with 
    early stopping for local greedy refinement.

    :parameter network: List of index signatures corresponding to each tensor in the network.
    :parameter node_ids: Subset of tensor indices to partition at the current recursion level. Defaults to `None`, 
                         which initializes tracking for all tensors (`0` to `N-1`).
    :parameter base_threshold: Maximum sub-network size to trigger early stopping and switch to greedy local search 
                               (default: 6).
    :parameter base_balance: Base weight penalty for partition size imbalance in BQM (default: 0.1).

    :returns A nested binary tuple representing the contraction tree topology 
             (e.g., `(((0, 1), 2), (3, 4))`), or a single node identifier if `N == 1`.
    """
def build_binary_contraction_tree_adap(
        network: list,
        node_ids: Optional[List[Any]] = None,
        base_threshold: int = 6,
        base_balance: float = 0.1
) -> Any:
    if node_ids is None:
        # Initialize node IDs to map original tensor positions in the network
        node_ids = list(range(len(network)))

    N = len(node_ids)

    # Trivial base cases: single tensor or a pair of tensors
    if N == 1:
        return node_ids[0]
    if N == 2:
        return (node_ids[0], node_ids[1])

    # Extract sub-network tensor signatures for the active node subset
    sub_network = [network[i] for i in node_ids]

    # For small sub-networks, switch to greedy search to save annealing overhead
    if N <= base_threshold:
        local_tree = build_greedy_tree(sub_network)

        # Helper function to map relative sub-network leaf indices back to absolute node IDs
        def map_tree(node: Union[Tuple[Any, Any], int]) -> Any:
            if isinstance(node, int):
                return node_ids[node]
            return (map_tree(node[0]), map_tree(node[1]))

        return map_tree(local_tree)

    # Adaptative QUBO Min-cut bisection ---
    part0_rel, part1_rel = solve_adaptive_min_cut_partition(
        sub_network,
        lambda_cut=1.0,
        base_balance=base_balance
    )

    # Map relative sub-network indices back to original absolute node IDs
    part0_abs = [node_ids[i] for i in part0_rel]
    part1_abs = [node_ids[i] for i in part1_rel]

    # Recursively build left and right binary subtrees with adaptive partitioning
    left_tree = build_binary_contraction_tree_adap(
        network, node_ids=part0_abs, base_threshold=base_threshold, base_balance=base_balance
    )
    right_tree = build_binary_contraction_tree_adap(
        network, node_ids=part1_abs, base_threshold=base_threshold, base_balance=base_balance
    )

    return left_tree, right_tree


def build_binary_contraction_tree_ea(
        network: list,
        node_ids: Optional[List[Any]] = None,
        base_threshold: int = 6
) -> Any:
    """
    Recursively constructs a binary contraction tree using top-down QUBO
    min-cut bisection for macroscopic cuts, switching to a fast greedy
    heuristic for small sub-networks (early stopping).

    Parameters
    ----------
    network : list
        List of index signatures corresponding to each tensor in the network.
    node_ids : list of int or Any, optional
        Subset of tensor indices to partition at the current recursion level.
        Defaults to `None`, which initializes tracking for all tensors (`0` to `N-1`).
    base_threshold : int, optional
        Maximum sub-network size to trigger early stopping and switch to
        greedy local search (default: 6).

    Returns
    -------
    tuple or int or Any
        A nested binary tuple representing the contraction tree topology
        (e.g., `(((0, 1), 2), (3, 4))`), or a single node identifier if `N == 1`.
    """
    if node_ids is None:
        # Initialize node IDs to map original tensor positions in the network
        node_ids = list(range(len(network)))

    N = len(node_ids)

    # Base cases: single tensor or a pair of tensors
    if N == 1:
        return node_ids[0]
    if N == 2:
        return (node_ids[0], node_ids[1])

    # Extract sub-network tensor signatures for the active node subset
    sub_network = [network[i] for i in node_ids]

    # --- EARLY STOPPING FOR ACCELERATION ---
    # Instantly solve local subtrees via greedy search without calling the annealer
    if N <= base_threshold:
        local_tree = build_greedy_tree(sub_network)

        # Helper function to map relative sub-network leaf indices back to absolute node IDs
        def map_tree(node: Union[Tuple[Any, Any], int]) -> Any:
            if isinstance(node, int):
                return node_ids[node]
            return (map_tree(node[0]), map_tree(node[1]))

        return map_tree(local_tree)

    # Execute QUBO bisection only for major macroscopic cuts (N > base_threshold)
    part0_rel, part1_rel = solve_min_cut_partition(
        sub_network,
        lambda_cut=1.0,
        lambda_balance=0.1
    )

    # Map relative sub-network indices back to original absolute node IDs
    part0_abs = [node_ids[i] for i in part0_rel]
    part1_abs = [node_ids[i] for i in part1_rel]

    # Recursively build left and right binary subtrees
    left_tree = build_binary_contraction_tree_ea(
        network, node_ids=part0_abs, base_threshold=base_threshold
    )
    right_tree = build_binary_contraction_tree_ea(
        network, node_ids=part1_abs, base_threshold=base_threshold
    )

    return (left_tree, right_tree)
