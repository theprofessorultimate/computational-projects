# Quantum Information

Two simulations of a two-qubit "quantum walk" game: a pair of qubits in the spin-singlet state moves on a 5×5 toroidal grid, their positions are measured, and the measurement outcome decides which gate is applied to their spins.

| Subproject | What it does | Tools |
|---|---|---|
| [`qic/`](qic/) | Python simulation and animation of the walk, tracking entanglement entropy; plus a Qiskit notebook building XOR/AND logic from CNOT and Toffoli gates | Python, NumPy, SciPy, matplotlib, Qiskit |
| [`quantum-checkers/`](quantum-checkers/) | Browser game engine that pits four measurement strategies (Random, Always-Z, Greedy, multi-armed bandit) against each other on the same walk | JavaScript, HTML canvas |

See each subfolder's README for how to run it.
