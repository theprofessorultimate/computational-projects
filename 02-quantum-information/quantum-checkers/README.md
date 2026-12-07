# Quantum Checkers: strategy simulation

**Question:** in a two-qubit walk game where you score by measuring qubit 2, which measurement strategy earns the most?

**Methods** (`quantum-engine.js`)
- State: a two-particle position wavefunction on a 5×5 torus (25×25 complex amplitudes) plus a 4-amplitude spin state, starting in the singlet.
- Each step: two propagation sub-steps to the four neighbours, a sampled position measurement, then a gate: **Case A** (positions agree in exactly one coordinate) applies a CNOT, **Case B** applies a Hadamard to a random qubit.
- On every Case A event each strategy may measure qubit 2 in X, Y or Z (or pass). The outcome (±1) is added to its score and the spin state collapses onto the measured eigenstate.
- Strategies: Random; Always-Z; Greedy (measures along the largest Bloch-vector component of qubit 2 if it exceeds 0.3); multi-armed bandit (discounted UCB, γ = 0.9). Each strategy runs on its own independent quantum state.
- `index.html` draws the grid, both qubits' Bloch vectors, cumulative scores, final results and an event log.

**Languages / tools:** JavaScript (no dependencies), HTML5 canvas.

**How to run:** open `index.html` in a browser (keep `quantum-engine.js` in the same folder). Choose T (number of Case A events) and the speed, then press **Run** or **Step**.

**Data:** none (simulation). **Results:** depend on the random run; the page reports the winning strategy and final scores.

**Completed:** [TODO: Abhi to fill in]
