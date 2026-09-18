"""

    This file contains all the benchmarks that were used to test and compare the contraction plans

"""

from benchmark.circuit_generator import generate_peps_network, generate_rqc_network, generate_qft_network, \
    generate_heavy_hex_network, generate_qaoa_network
from benchmark.utils import compare_contraction_plans

if __name__ == "__main__":

    # ---------------------- QAOA ----------------------
    print("===== Evaluating QAOA (20 qubits, 3-Regular, p=3) =====")
    qaoa_net = generate_qaoa_network(num_qubits=20, p_layers=3)
    compare_contraction_plans(qaoa_net, default_dim=2)

    # -------------------- IBM Heavy-Hex --------------------
    print("===== Evaluating IBM Heavy-Hex (19 qubits, depth D=6) =====")
    heavy_hex_net = generate_heavy_hex_network(distance=3, depth=6)
    compare_contraction_plans(heavy_hex_net, default_dim=2)

    # ----------------------- QFT -----------------------
    for i in range(15, 20, 2):
        print(f"===== Evaluating QFT N={i} =====")
        peps = generate_qft_network(i)
        compare_contraction_plans(peps, default_dim=2)

    # ----------------------- RQC -----------------------
    for i in range(4, 7):
        print(f"===== Evaluating RQC 2D ({i}x{i} qubits, depth D={i}) =====")
        rqc_network = generate_rqc_network(n_rows=i, n_cols=i, depth=i)
        compare_contraction_plans(rqc_network, default_dim=2)

    # ---------------------- PEPS ----------------------
    for i in range(4, 8):
        print(f"===== Evaluating PEPS {i}x{i} (N={i * i}) =====")
        peps = generate_peps_network(i, i)
        compare_contraction_plans(peps, default_dim=2)
