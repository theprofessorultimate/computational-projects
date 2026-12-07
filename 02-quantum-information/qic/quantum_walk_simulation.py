#!/usr/bin/env python3
"""
Quantum Walk Simulation: Two qubits in the spin-singlet state on a 5x5 toroidal grid.

- Initial state: |psi> = 1/sqrt(2) (|ud> - |du>), both qubits at the origin.
- Free propagation via continuous-time quantum walk (discrete Laplacian Hamiltonian).
- Periodic position measurements (spins unobserved).
- Post-measurement gates:
    * If positions agree in exactly one coordinate: CNOT (control = qubit
      with the more positive value of the OTHER coordinate).
    * Otherwise: Hadamard on a randomly chosen qubit.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # non-interactive backend for saving
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.linalg import expm

# ═══════════════════════════════════════════════════════════════════════════════
# Parameters
# ═══════════════════════════════════════════════════════════════════════════════
N         = 5                                # grid points per dimension
COORDS    = np.array([-2, -1, 0, 1, 2])      # coordinate labels
K         = 2                                # measure every K increments of 1/N
DT        = K / N                            # propagation time between measurements
NUM_STEPS = 80                               # measurement cycles
SEED      = 42
TRAIL_LEN = 20                               # position-trail length in animation

np.random.seed(SEED)

# ═══════════════════════════════════════════════════════════════════════════════
# Build propagator
# ═══════════════════════════════════════════════════════════════════════════════
def _laplacian_1d(n):
    """Discrete Laplacian on an n-point periodic lattice."""
    H = np.zeros((n, n))
    for j in range(n):
        H[j, j] = 2.0
        H[j, (j + 1) % n] = -1.0
        H[j, (j - 1) % n] = -1.0
    return H

U1D = expm(-1j * _laplacian_1d(N) * DT)     # 5x5 unitary, precomputed once

# ═══════════════════════════════════════════════════════════════════════════════
# Quantum helpers
# ═══════════════════════════════════════════════════════════════════════════════
def _apply_U_axis(psi, U, axis):
    """Contract unitary U with one axis of the state tensor."""
    psi = np.moveaxis(psi, axis, 0)
    shape = psi.shape
    result = (U @ psi.reshape(N, -1)).reshape(shape)
    return np.moveaxis(result, 0, axis)


def free_evolve(psi):
    """Propagate both particles freely for time DT (spin unchanged)."""
    for ax in range(4):                      # x1, y1, x2, y2
        psi = _apply_U_axis(psi, U1D, ax)
    return psi


def measure_positions(psi):
    """Project onto a position eigenstate; return (indices, spin_state, prob)."""
    prob = np.sum(np.abs(psi) ** 2, axis=(4, 5))
    prob /= prob.sum()
    idx  = np.random.choice(prob.size, p=prob.ravel())
    pos  = np.unravel_index(idx, (N, N, N, N))
    spin = psi[pos[0], pos[1], pos[2], pos[3], :, :].copy()
    spin /= np.linalg.norm(spin)
    return pos, spin, prob


def cnot(spin, ctrl, tgt):
    """CNOT on the 2-qubit spin state (ctrl, tgt in {1, 2})."""
    out = np.zeros_like(spin)
    for s1 in range(2):
        for s2 in range(2):
            if ctrl == 1:
                out[s1, s1 ^ s2] += spin[s1, s2]
            else:
                out[s1 ^ s2, s2] += spin[s1, s2]
    return out


def hadamard_one(spin, qubit):
    """Hadamard on one qubit of the 2-qubit spin state."""
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    return H @ spin if qubit == 1 else spin @ H.T


def post_meas_gate(pos, spin):
    """Decide and apply the spin gate dictated by the measurement outcome."""
    x1, y1 = COORDS[pos[0]], COORDS[pos[1]]
    x2, y2 = COORDS[pos[2]], COORDS[pos[3]]
    same_x, same_y = (x1 == x2), (y1 == y2)

    if same_x != same_y:                      # agree in exactly one coordinate
        if same_x:                             # same x  ->  compare y values
            ctrl = 1 if y1 > y2 else 2
        else:                                  # same y  ->  compare x values
            ctrl = 1 if x1 > x2 else 2
        tgt  = 3 - ctrl
        spin = cnot(spin, ctrl, tgt)
        tag  = f"CNOT  Q{ctrl}\u2192Q{tgt}"
    else:                                      # same position or fully disjoint
        q    = np.random.choice([1, 2])
        spin = hadamard_one(spin, q)
        tag  = f"H on Q{q}"
    return spin, tag


def entanglement_entropy(spin):
    """Von Neumann entropy of qubit-1 reduced density matrix (in bits)."""
    rho  = spin @ spin.conj().T
    eigs = np.linalg.eigvalsh(rho)
    eigs = eigs[eigs > 1e-12]
    return float(-np.sum(eigs * np.log2(eigs)))

# ═══════════════════════════════════════════════════════════════════════════════
# Simulation
# ═══════════════════════════════════════════════════════════════════════════════
psi = np.zeros((N, N, N, N, 2, 2), dtype=complex)
psi[2, 2, 2, 2, 0, 1] =  1.0 / np.sqrt(2)   # |up,down>
psi[2, 2, 2, 2, 1, 0] = -1.0 / np.sqrt(2)   # -|down,up>

records = []
for step in range(NUM_STEPS):
    psi = free_evolve(psi)
    pos, spin, prob = measure_positions(psi)
    spin, gate_tag  = post_meas_gate(pos, spin)

    prob1 = prob.sum(axis=(2, 3))              # marginal over Q2 position
    prob2 = prob.sum(axis=(0, 1))              # marginal over Q1 position

    records.append(dict(
        pos=pos, spin=spin.copy(), gate=gate_tag,
        prob1=prob1, prob2=prob2,
        x1=COORDS[pos[0]], y1=COORDS[pos[1]],
        x2=COORDS[pos[2]], y2=COORDS[pos[3]],
        entropy=entanglement_entropy(spin),
    ))

    # rebuild localized state for next cycle
    psi = np.zeros((N, N, N, N, 2, 2), dtype=complex)
    psi[pos[0], pos[1], pos[2], pos[3], :, :] = spin

print(f"Simulation complete  ({NUM_STEPS} steps)")

# ═══════════════════════════════════════════════════════════════════════════════
# Animation
# ═══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(14, 10))
fig.patch.set_facecolor("#fafafa")
gs = fig.add_gridspec(3, 2, hspace=0.40, wspace=0.30,
                      left=0.07, right=0.96, top=0.92, bottom=0.06)

ax_p1  = fig.add_subplot(gs[0, 0])
ax_p2  = fig.add_subplot(gs[0, 1])
ax_grd = fig.add_subplot(gs[1, :])
ax_spn = fig.add_subplot(gs[2, 0])
ax_ent = fig.add_subplot(gs[2, 1])

fig.suptitle("Singlet-State Quantum Walk on 5\u00d75 Torus  (k = %d)" % K,
             fontsize=14, fontweight="bold")

SPIN_LABELS = ["|uu\u27E9", "|ud\u27E9", "|du\u27E9", "|dd\u27E9"]
SPIN_COLORS = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"]


def draw_frame(frame):
    d = records[frame]

    # -- marginal probability heatmaps --
    for ax, prob, title, cmap, qx, qy, mc in [
        (ax_p1, d["prob1"], "Qubit 1 position probability", "Blues",
         d["x1"], d["y1"], "red"),
        (ax_p2, d["prob2"], "Qubit 2 position probability", "Reds",
         d["x2"], d["y2"], "blue"),
    ]:
        ax.clear()
        vmax = max(float(prob.max()), 0.25)
        ax.imshow(prob.T, origin="lower", cmap=cmap,
                  extent=[-2.5, 2.5, -2.5, 2.5], vmin=0, vmax=vmax)
        ax.plot(qx, qy, "*", color=mc, ms=14,
                markeredgecolor="k", markeredgewidth=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(COORDS); ax.set_yticks(COORDS)
        ax.set_xlabel("x"); ax.set_ylabel("y")

    # -- main grid view --
    ax_grd.clear()
    ax_grd.set_xlim(-2.9, 2.9); ax_grd.set_ylim(-2.9, 2.9)
    ax_grd.set_aspect("equal")
    ax_grd.set_title(f"Step {frame+1}/{NUM_STEPS}   |   {d['gate']}", fontsize=11)

    for c in COORDS:
        ax_grd.axhline(c, color="#e8e8e8", lw=0.5, zorder=0)
        ax_grd.axvline(c, color="#e8e8e8", lw=0.5, zorder=0)
        for c2 in COORDS:
            ax_grd.plot(c, c2, "o", color="#d0d0d0", ms=5, zorder=1)

    # trail
    t0 = max(0, frame - TRAIL_LEN + 1)
    for i in range(t0, frame + 1):
        frac  = (i - t0) / max(frame - t0, 1)
        alpha = 0.12 + 0.88 * frac
        sz    = 5 + 7 * frac
        r     = records[i]
        ax_grd.plot(r["x1"], r["y1"], "s", color="dodgerblue",
                    ms=sz, alpha=alpha, markeredgewidth=0.3, zorder=2)
        ax_grd.plot(r["x2"], r["y2"], "^", color="tomato",
                    ms=sz, alpha=alpha, markeredgewidth=0.3, zorder=2)

    # current positions (offset if co-located)
    ox = 0.18 if (d["x1"] == d["x2"] and d["y1"] == d["y2"]) else 0
    ax_grd.plot(d["x1"] - ox, d["y1"], "s", color="dodgerblue", ms=14,
                mec="k", mew=1.5, zorder=3,
                label=f"Q1 ({d['x1']},{d['y1']})")
    ax_grd.plot(d["x2"] + ox, d["y2"], "^", color="tomato", ms=14,
                mec="k", mew=1.5, zorder=3,
                label=f"Q2 ({d['x2']},{d['y2']})")
    ax_grd.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax_grd.set_xticks(COORDS); ax_grd.set_yticks(COORDS)

    # -- spin-state bar chart --
    ax_spn.clear()
    sp    = d["spin"]
    probs = [abs(sp[i, j]) ** 2 for i, j in [(0,0),(0,1),(1,0),(1,1)]]
    bars  = ax_spn.bar(SPIN_LABELS, probs, color=SPIN_COLORS,
                       edgecolor="k", linewidth=0.4)
    ax_spn.set_ylim(0, 1.15)
    ax_spn.set_ylabel("Probability")
    ax_spn.set_title(f"Spin state   S = {d['entropy']:.3f} bit", fontsize=10)
    for bar, p in zip(bars, probs):
        if p > 0.03:
            ax_spn.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.03,
                        f"{p:.2f}", ha="center", fontsize=8)

    # -- entanglement entropy time series --
    ax_ent.clear()
    steps = range(1, frame + 2)
    ents  = [records[i]["entropy"] for i in range(frame + 1)]
    ax_ent.fill_between(steps, 0, ents, color="plum", alpha=0.3)
    ax_ent.plot(steps, ents, "-", color="purple", lw=1.4)
    ax_ent.plot(frame + 1, d["entropy"], "o", color="purple", ms=5)
    ax_ent.axhline(1.0, color="grey", ls="--", lw=0.8, alpha=0.5)
    ax_ent.set_xlim(0, NUM_STEPS + 1)
    ax_ent.set_ylim(-0.05, 1.18)
    ax_ent.set_xlabel("Measurement step")
    ax_ent.set_ylabel("S  (bits)")
    ax_ent.set_title("Entanglement entropy", fontsize=10)
    ax_ent.text(NUM_STEPS * 0.82, 1.06, "max = 1 bit",
                fontsize=7, color="grey", ha="center")

    return []


print("Rendering animation ...")
anim = FuncAnimation(fig, draw_frame, frames=NUM_STEPS,
                     interval=350, blit=False)
anim.save("quantum_walk_singlet.gif",
          writer=PillowWriter(fps=4), dpi=90)
print("Saved:  quantum_walk_singlet.gif")
