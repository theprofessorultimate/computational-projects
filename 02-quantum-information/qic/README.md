# Singlet-state quantum walk and quantum logic gates

**Question:** how does entanglement between two qubits evolve when their spatial positions are repeatedly measured and the outcomes trigger spin gates?

**Methods**
- `quantum_walk_simulation.py`: two qubits start in the singlet state (|ud⟩ − |du⟩)/√2 at the origin of a 5×5 torus. Each cycle propagates both freely with a continuous-time quantum walk (U = exp(−iHΔt), H = discrete periodic Laplacian), samples a position measurement, then applies a CNOT if the qubits agree in exactly one coordinate (control = qubit with the larger other coordinate), otherwise a Hadamard on a random qubit. It tracks the von Neumann entanglement entropy of qubit 1 and animates 80 steps.
- `quantum_circuit.ipynb`: classical XOR (CNOT) and AND (Toffoli with an ancilla) built as Qiskit circuits and run on the Aer simulator; a final cell applies H then CNOT to two input bits.

**Languages / libraries:** Python 3, NumPy, SciPy, matplotlib (Pillow writer); Qiskit, qiskit-aer (notebook). See `requirements.txt`.

**How to run**
```bash
pip install -r requirements.txt
python quantum_walk_simulation.py        # writes quantum_walk_singlet.gif (seed 42)
jupyter notebook quantum_circuit.ipynb   # written for Google Colab; the first cell pip-installs Qiskit
```

**Data:** none (pure simulation).

**Outputs:** `quantum_walk_singlet.gif`: position probability heatmaps, grid trail, spin-state probabilities and entanglement entropy per step. Notebook output: xor(1,0)=1, xor(1,1)=0, and_gate(1,1)=1, and_gate(1,0)=0.

**Completed:** [TODO: Abhi to fill in]
