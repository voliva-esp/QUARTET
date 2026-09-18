"""

    This file contains classical contraction plans that will be included for comparing against the implemented ones

"""

from typing import Any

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