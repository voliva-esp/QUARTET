"""

    This file contains all the benchmarks that were used to test and compare the contraction plans

"""

from benchmark.circuit_generator import generate_peps_network
from benchmark.utils import compare_contraction_plans

if __name__ == "__main__":
    for i in range(4, 8):
        # PEPS
        print(f"===== Evaluating PEPS {i}x{i} (N={i * i}) =====")
        peps = generate_peps_network(i, i)
        results = compare_contraction_plans(peps, default_dim=2)
