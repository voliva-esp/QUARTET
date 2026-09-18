"""

    This files contains the definitions for the generators of all the circuits and tensor networks that will be
    used to test and compare the different strategies.

"""

from typing import List, Tuple

"""
    Generates the index signature topology for a 2D Projected Entangled Pair States (PEPS) tensor network on an 
    lx x ly square lattice.

    :parameter lx: Number of rows in the 2D grid.
    :parameter ly: Number of columns in the 2D grid.

    :returns A list where each element is a tuple containing the index labels (virtual bonds and physical index) 
             for a tensor at grid site (r, c).
"""
def generate_peps_network(lx: int, ly: int) -> List[Tuple[str, ...]]:
    network = []
    for r in range(lx):
        for c in range(ly):
            indices = []

            # Internal virtual bonds (horizontal and vertical)
            if c < ly - 1:
                indices.append(f"h_{r}_{c}")        # Right virtual bond
            if c > 0:
                indices.append(f"h_{r}_{c-1}")      # Left virtual bond
            if r < lx - 1:
                indices.append(f"v_{r}_{c}")        # Down virtual bond
            if r > 0:
                indices.append(f"v_{r-1}_{c}")      # Up virtual bond

            # External physical index (uncontracted)
            indices.append(f"phys_{r}_{c}")
            network.append(tuple(indices))

    return network
