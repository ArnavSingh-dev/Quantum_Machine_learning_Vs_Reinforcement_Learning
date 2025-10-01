from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt

def initialize_circuit():
    
    qc = QuantumCircuit(4)
    
    qc.h(range(4))
    return qc

def apply_quantum_walk(qc, steps):
    
    for _ in range(steps):
        pass  

def measure_circuit(qc):
    qc.measure_all()

def run_quantum_walk(steps=5):
    qc = initialize_circuit()
    apply_quantum_walk(qc, steps)
    measure_circuit(qc)

    simulator = AerSimulator()
    job = simulator.run(qc, shots=1000)
    result = job.result()
    counts = result.get_counts(qc)
    return counts

def visualize_walk(counts):
    plot_histogram(counts)
    plt.show()

counts = run_quantum_walk(steps=5)
visualize_walk(counts)
