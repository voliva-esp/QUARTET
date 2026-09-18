"""

    This file contains classical contraction plans that will be included for comparing against the implemented ones

"""

import cotengra as ctg

from typing import Any

def path_to_binary_tree(path, N):
    """Convierte un path de contracción lineal (estilo opt_einsum) en una tupla anidada binaria."""
    active = list(range(N))
    for i, j in path:
        first, second = min(i, j), max(i, j)
        t_second = active.pop(second)
        t_first = active.pop(first)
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

def build_cotengra_tree(network, dim_dict=None, default_dim=2, max_repeats=100):
    """
    Construye el árbol de contracción usando HyperOptimizer de cotengra
    y lo convierte a la estructura de tupla binaria anidada.
    """
    if dim_dict is None:
        dim_dict = {}

    inputs = [
        tuple(str(i).strip() for i in (t if isinstance(t, (list, tuple, set)) else [t]))
        for t in network
    ]

    all_counts = {}
    for t in inputs:
        for idx in t:
            all_counts[idx] = all_counts.get(idx, 0) + 1
    output = tuple(idx for idx, count in all_counts.items() if count == 1)

    all_indices = set(all_counts.keys())
    size_dict = {idx: dim_dict.get(idx, default_dim) for idx in all_indices}

    opt = ctg.HyperOptimizer(
        minimize="flops",
        max_repeats=max_repeats,
        reconf_opts={},
        progbar=False,
    )

    tree = opt.search(inputs, output, size_dict)

    # Extraer el path lineal de cotengra y convertirlo a tupla anidada
    path = tree.get_path()
    return path_to_binary_tree(path, len(network))
