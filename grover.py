import numpy as np
import time
import random
import matplotlib.pyplot as plt

# --- Qiskit Imports ---
# Make sure you have qiskit and qiskit_aer installed:
# pip install qiskit qiskit_aer
from qiskit import QuantumCircuit, transpile
from qiskit_aer import Aer
from qiskit.visualization import plot_histogram

# ======================================================================
# PART 1: CLASSICAL LINEAR SEARCH
# ======================================================================

def linear_search(database, target):
    """
    Performs a classical linear search.
    A "step" is defined as one comparison.
    """
    print("--- Starting Classical Linear Search ---")
    start_time = time.perf_counter()
    steps = 0
    for item in database:
        steps += 1  # Each check is one step
        if item == target:
            end_time = time.perf_counter()
            print(f"Classical search found '{item}' in {steps} steps.")
            return item, steps, end_time - start_time
    
    end_time = time.perf_counter()
    print("Classical search did not find the target.")
    return None, steps, end_time - start_time

# ======================================================================
# PART 2: QUANTUM GROVER'S ALGORITHM
# ======================================================================

def create_oracle(circuit, marked_state):
    n = len(marked_state)
    for i, bit in enumerate(reversed(marked_state)):
        if bit == '0':
            circuit.x(i)
    
    circuit.h(n - 1)
    circuit.mcx(list(range(n - 1)), n - 1)
    circuit.h(n - 1)

    for i, bit in enumerate(reversed(marked_state)):
        if bit == '0':
            circuit.x(i)

def create_diffuser(circuit, n_qubits):
    circuit.h(range(n_qubits))
    circuit.x(range(n_qubits))
    circuit.h(n_qubits - 1)
    circuit.mcx(list(range(n_qubits - 1)), n_qubits - 1)
    circuit.h(n_qubits - 1)
    circuit.x(range(n_qubits))
    circuit.h(range(n_qubits))

def grover_search(n_qubits, marked_state):
    """
    Performs Grover's search.
    A "step" is defined as one Grover iteration (Oracle + Diffuser).
    """
    print("\n--- Starting Quantum Grover's Search (Simulation) ---")
    start_time = time.perf_counter()

    N = 2**n_qubits
    num_iterations = int(np.pi / 4 * np.sqrt(N))
    print(f"Grover's algorithm will use {num_iterations} iterations (steps).")

    grover_circuit = QuantumCircuit(n_qubits)
    grover_circuit.h(range(n_qubits))
    grover_circuit.barrier()

    for _ in range(num_iterations):
        create_oracle(grover_circuit, marked_state)
        grover_circuit.barrier()
        create_diffuser(grover_circuit, n_qubits)
        grover_circuit.barrier()

    grover_circuit.measure_all()
    
    simulator = Aer.get_backend('qasm_simulator')
    transpiled_circuit = transpile(grover_circuit, simulator)
    result = simulator.run(transpiled_circuit, shots=1024).result()
    counts = result.get_counts()
    
    most_frequent_result = max(counts, key=counts.get)
    end_time = time.perf_counter()
    
    print(f"Grover's search found '{most_frequent_result}' as the most likely result.")
    return most_frequent_result, num_iterations, end_time - start_time, counts


# ======================================================================
# PART 3: MAIN EXECUTION AND COMPARISON
# ======================================================================

if __name__ == "__main__":
    # --- SETUP ---
    n_qubits = 8
    N = 2**n_qubits
    search_space = [format(i, f'0{n_qubits}b') for i in range(N)]
    marked_item = random.choice(search_space)
    
    print(f"Search Space Size (N): {N}")
    print(f"Searching for item: '{marked_item}'\n")

    # --- RUN ALGORITHMS ---
    classical_result, classical_steps, classical_time = linear_search(search_space, marked_item)
    grover_result, grover_steps, grover_time, grover_counts = grover_search(n_qubits, marked_item)

    # --- SUMMARY ---
    print("\n==========================================================")
    print("                 COMPARISON SUMMARY")
    print("==========================================================")
    print(f"Search Space Size (N) = {N}\n")
    
    print("--------- STEPS (ALGORITHMIC COMPLEXITY) ---------")
    print(f"Classical Linear Search Steps: {classical_steps}         (Complexity: O(N))")
    print(f"Grover's Algorithm Iterations: {grover_steps}       (Complexity: O(sqrt(N)))")
    speedup_ratio = classical_steps / grover_steps if grover_steps > 0 else float('inf')
    print(f"--> Theoretical Speedup (Ratio of Steps): {speedup_ratio:.2f}x\n")
    
    print("-------------- TIME (EXECUTION ON THIS PC) ---------------")
    print(f"Classical Linear Search Time: {classical_time:.6f} seconds")
    print(f"Grover's Simulation Time:     {grover_time:.6f} seconds")
    print("\n** IMPORTANT NOTE ON TIME **")
    print("The simulation of a quantum algorithm on a classical computer is exponentially")
    print("slow. The 'Grover's Simulation Time' is NOT representative of the speed on")
    print("actual quantum hardware. The real advantage is shown in the number of STEPS,")
    print("which represents the number of queries to the oracle (the black box).")
    print("==========================================================")
    
    # ======================================================================
    # PART 4: VISUALIZATION (*** NEW SECTION ***)
    # ======================================================================
    
    # 1. Plot the results of the quantum search (the original histogram)
    plot_histogram(grover_counts, title=f"Grover's Algorithm - Measurement Results for N={N}")

    # 2. Create a NEW plot to compare the number of steps
    print("\nDisplaying comparison graphs...")
    
    # Data for the bar chart
    algorithms = ['Classical Linear Search', "Grover's Algorithm"]
    steps_data = [classical_steps, grover_steps]

    # Create figure and axes for the bar chart
    fig, ax = plt.subplots(figsize=(8, 6))

    # Create the bars, with different colors for clarity
    bars = ax.bar(algorithms, steps_data, color=['#1f77b4', '#ff7f0e'])

    # Add labels and title for clarity
    ax.set_ylabel('Number of Steps (Oracle Queries)')
    ax.set_title(f'Algorithmic Steps Comparison (N = {N})')
    
    # Add the exact number on top of each bar for better readability
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval, int(yval), va='bottom', ha='center')

    # Display both plot windows
    plt.show()