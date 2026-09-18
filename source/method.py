import dimod
import neal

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
