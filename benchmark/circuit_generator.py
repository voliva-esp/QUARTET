"""

    This files contains the definitions for the generators of all the circuits and tensor networks that will be
    used to test and compare the different strategies.

"""

import networkx as nx
import random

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

"""
    Generates the index signature topology for a 2D Random Quantum Circuit (RQC) tensor network.

    :parameter n_rows: Number of rows in the physical 2D qubit grid layout.
    :parameter n_cols: Number of columns in the physical 2D qubit grid layout.
    :parameter depth: Circuit depth (number of gate cycles/layers).
    :parameter seed: Random seed for reproducibility (default: 42).

    :returns A list of index signature tuples for each tensor (state vector inputs, 1-qubit gates, and 2-qubit gates) 
             in the quantum circuit network.
"""
def generate_rqc_network(
    n_rows: int,
    n_cols: int,
    depth: int,
    seed: int = 42
) -> List[Tuple[str, ...]]:

    random.seed(seed)
    network = []

    # Track the active wire/index label for each qubit at spatial site (r, c)
    qubit_wire = {(r, c): f"q_{r}_{c}_t0" for r in range(n_rows) for c in range(n_cols)}

    # Initial state preparation (|0>) tensors for each qubit (1-leg leaf tensors)
    for (r, c), wire in qubit_wire.items():
        network.append((wire,))

    # Apply gate layers sequentially over time
    for t in range(1, depth + 1):

        # Single-qubit gate layer (2-leg tensors)
        for r in range(n_rows):
            for c in range(n_cols):
                old_wire = qubit_wire[(r, c)]
                new_wire = f"q_{r}_{c}_t{t}"
                network.append((old_wire, new_wire))
                qubit_wire[(r, c)] = new_wire

        # Two-qubit gate layer (alternating between horizontal and vertical couplings)
        for r in range(n_rows):
            for c in range(n_cols):
                targets = []

                # Horizontal couplings on even cycles, vertical on odd cycles
                if t % 2 == 0 and c < n_cols - 1:
                    targets.append((r, c + 1))
                elif t % 2 != 0 and r < n_rows - 1:
                    targets.append((r + 1, c))

                for tr, tc in targets:
                    w1_in = qubit_wire[(r, c)]
                    w2_in = qubit_wire[(tr, tc)]
                    w1_out = f"q_{r}_{c}_t{t}_2q"
                    w2_out = f"q_{tr}_{tc}_t{t}_2q"

                    # 4-leg tensor representing a two-qubit gate interaction
                    network.append((w1_in, w2_in, w1_out, w2_out))
                    qubit_wire[(r, c)] = w1_out
                    qubit_wire[(tr, tc)] = w2_out

    return network

"""
    Generates the index signature topology for a quantum circuit tensor network defined on IBM's Heavy-Hex 
    lattice architecture. The Heavy-Hex graph is constructed by subdividing each edge of a pure 
    hexagonal lattice graph with a degree-2 vertex (arm qubit).

    :parameter distance: Code distance determining the size of the Heavy-Hex lattice (default: 3, which yields 
                         around 38 qubits).
    :parameter depth: Circuit depth representing the number of time evolution cycles (default: 6).
    :parameter seed: Random seed for reproducibility (default: 42).

    :returns A list of index signature tuples for each tensor (state preparation, 1-qubit gates, and 2-qubit gates) 
             in the Heavy-Hex quantum circuit network.
"""
def generate_heavy_hex_network(
        distance: int = 3,
        depth: int = 6,
        seed: int = 31
) -> List[Tuple[str, ...]]:

    random.seed(seed)

    # 1. Native Heavy-Hex graph construction via edge subdivision
    m = (distance + 1) // 2
    n = distance
    hex_g = nx.hexagonal_lattice_graph(m, n)

    G = nx.Graph()
    node_map = {node: i for i, node in enumerate(hex_g.nodes())}
    next_node_id = len(node_map)

    # Subdivide each hexagonal edge by inserting a degree-2 node (arm qubit)
    for u, v in hex_g.edges():
        u_id = node_map[u]
        v_id = node_map[v]
        arm_id = next_node_id
        next_node_id += 1
        G.add_edge(u_id, arm_id)
        G.add_edge(arm_id, v_id)

    # 2. Build the circuit tensor network representation
    network = []

    # Track active wire/index label for each qubit node in the Heavy-Hex graph
    qubit_wire = {v: f"q_{v}_t0" for v in G.nodes()}

    # Initial state preparation (|0>) tensors for each qubit (1-leg leaf tensors)
    for v, w in qubit_wire.items():
        network.append((w,))

    # Time evolution layers
    for t in range(1, depth + 1):

        # Single-qubit gate layer (2-leg tensors)
        for v in G.nodes():
            w_in = qubit_wire[v]
            w_out = f"q_{v}_t{t}"
            network.append((w_in, w_out))
            qubit_wire[v] = w_out

        # Interleaved two-qubit gate layer on Heavy-Hex couplings
        edges_step = [e for i, e in enumerate(G.edges()) if (i + t) % 2 == 0]

        for u, v in edges_step:
            w1_in, w2_in = qubit_wire[u], qubit_wire[v]
            w1_out = f"q_{u}_t{t}_2q"
            w2_out = f"q_{v}_t{t}_2q"

            # 4-leg tensor representing a two-qubit gate interaction
            network.append((w1_in, w2_in, w1_out, w2_out))
            qubit_wire[u] = w1_out
            qubit_wire[v] = w2_out

    return network

"""
    Generates the index signature topology for a Quantum Approximate Optimization Algorithm (QAOA) 
    circuit tensor network for Max-Cut on a 3-regular graph.

    :parameter num_qubits: Total number of qubits/nodes in the graph (default: 20).
    :parameter p_layers: Number of QAOA layers/steps (circuit depth parameter p, default: 2).
    :parameter seed: Random seed for generating the random 3-regular problem graph (default: 42).

    :returns A list of index signature tuples for each tensor (state preparation, 2-qubit cost unitary gates, 
             and 1-qubit mixer unitary gates) in the QAOA network.
"""
def generate_qaoa_network(
        num_qubits: int = 20,
        p_layers: int = 2,
        seed: int = 42
) -> List[Tuple[str, ...]]:

    # Generate a random 3-regular graph (each qubit node connects to exactly 3 neighbors)
    G = nx.random_regular_graph(d=3, n=num_qubits, seed=seed)
    network = []

    # Track active wire/index label for each qubit node
    qubit_wire = {v: f"q_{v}_t0" for v in G.nodes()}

    # Initial state preparation (|+> state) for each qubit (1-leg leaf tensors)
    for v, w in qubit_wire.items():
        network.append((w,))

    # QAOA evolution layers
    for l in range(1, p_layers + 1):
        # Cost Operator U(C, gamma): 2-qubit ZZ interaction gates along graph edges
        for u, v in G.edges():
            w1_in, w2_in = qubit_wire[u], qubit_wire[v]
            w1_out = f"q_{u}_l{l}_e{v}"
            w2_out = f"q_{v}_l{l}_e{u}"

            # 4-leg tensor representing a two-qubit cost gate
            network.append((w1_in, w2_in, w1_out, w2_out))
            qubit_wire[u] = w1_out
            qubit_wire[v] = w2_out

        # Mixer Operator U(B, beta): 1-qubit single X-rotation gates on each node
        for v in G.nodes():
            w_in = qubit_wire[v]
            w_out = f"q_{v}_l{l}_mix"

            # 2-leg tensor representing a single-qubit mixer gate
            network.append((w_in, w_out))
            qubit_wire[v] = w_out

    return network

"""
    Generates the index signature topology for a Quantum Fourier Transform (QFT) circuit tensor network. Applies 
    single-qubit Hadamard gates followed by variable-distance controlled-phase rotation gates between target 
    and remaining qubits.

    :parameter num_qubits: Total number of qubits in the circuit (default: 16).

    :returns A list of index signature tuples for each tensor (initial state preparation, 1-qubit Hadamard gates, 
             and 2-qubit controlled-phase gates) in the QFT network.
"""
def generate_qft_network(num_qubits: int = 16) -> List[Tuple[str, ...]]:
    network = []

    # Track active wire/index label for each qubit line
    qubit_wire = {i: f"q_{i}_t0" for i in range(num_qubits)}

    # Initial state preparation (|0>) for each qubit (1-leg leaf tensors)
    for w in qubit_wire.values():
        network.append((w,))

    step = 1
    for i in range(num_qubits):

        # Apply single-qubit Hadamard gate (2-leg tensor)
        w_in = qubit_wire[i]
        w_out = f"q_{i}_t{step}"
        network.append((w_in, w_out))
        qubit_wire[i] = w_out
        step += 1

        # Apply long-range Controlled-Phase gates to subsequent qubits (4-leg tensors)
        for j in range(i + 1, num_qubits):
            w1_in, w2_in = qubit_wire[i], qubit_wire[j]
            w1_out = f"q_{i}_t{step}"
            w2_out = f"q_{j}_t{step}"

            # 4-leg tensor representing a controlled-phase gate interaction
            network.append((w1_in, w2_in, w1_out, w2_out))
            qubit_wire[i] = w1_out
            qubit_wire[j] = w2_out
            step += 1

    return network
