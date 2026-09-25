"""
Question-5(b)
=======
"""

import matplotlib.pyplot as plt
import numpy as np

# pyright: standard

# --- Simulation Parameters ---
np.random.seed(42)
n_normal = 6
n_adv = 1
n_total = n_normal + n_adv
F = 1  # Bounded local adversaries
iterations = 200

# Local minimizers for normal nodes (1 to 6)
theta = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
x_star_true = np.mean(theta)  # 3.5


# Step-size schedule: alpha_t = 1 / (t + 10)^0.6
def step_size(t: float) -> float:
    return float(1.0 / ((t + 10) ** 0.6))


# Graph Topology: Complete Graph K_7 (Is 3-robust, satisfying 2F+1 for F=1)
adj_matrix = np.ones((n_total, n_total)) - np.eye(n_total)

# Initial States
x_init = np.array([0.0, 1.0, 2.0, 5.0, 6.0, 7.0, 50.0])

# State Arrays
x_std = x_init.copy()
x_lf = x_init.copy()

history_std = np.zeros((iterations, n_normal))
history_lf = np.zeros((iterations, n_normal))

# --- Main Simulation Loop ---
for t in range(iterations):
    alpha = step_size(t)

    # 1. Standard Distributed Subgradient Descent (Unfiltered)
    x_std_next = np.zeros(n_total)
    for i in range(n_normal):
        # Average over all neighbors + self
        neighbors = np.where(adj_matrix[i] == 1)[0]
        nbr_states = np.append(x_std[neighbors], x_std[i])
        consensus_term = np.mean(nbr_states)

        # Subgradient update
        grad = x_std[i] - theta[i]
        x_std_next[i] = consensus_term - alpha * grad

    x_std_next[n_normal] = 50.0  # Adversary stays corrupted
    x_std = x_std_next.copy()
    history_std[t] = x_std[:n_normal]

    # 2. Local Filtering (LF) Dynamics (MSR Trimming)
    x_lf_next = np.zeros(n_total)
    for i in range(n_normal):
        # Gather neighbor states
        neighbors = np.where(adj_matrix[i] == 1)[0]
        nbr_states = x_lf[neighbors]

        # Trim F highest and F lowest values relative to own state x_i
        higher = np.sort(nbr_states[nbr_states > x_lf[i]])
        lower = np.sort(nbr_states[nbr_states < x_lf[i]])

        # Trim up to F values from each end
        trimmed_higher = higher[:-F] if len(higher) >= F else np.array([])
        trimmed_lower = lower[F:] if len(lower) >= F else np.array([])
        same = nbr_states[nbr_states == x_lf[i]]

        # Retained set R_i + self
        retained = np.concatenate(([x_lf[i]], same, trimmed_higher, trimmed_lower))

        # Equal weight consensus over retained set
        consensus_term = np.mean(retained)

        # Subgradient update
        grad = x_lf[i] - theta[i]
        x_lf_next[i] = consensus_term - alpha * grad

    x_lf_next[n_normal] = 50.0  # Adversary stays corrupted
    x_lf = x_lf_next.copy()
    history_lf[t] = x_lf[:n_normal]

# --- Plotting Results ---
plt.figure(figsize=(12, 5))

# Plot Standard DSD
plt.subplot(1, 2, 1)
for i in range(n_normal):
    plt.plot(history_std[:, i], label=f"Node {i + 1} (θ={theta[i]})")
plt.axhline(
    x_star_true, color="black", linestyle="--", label=f"True Optimal ({x_star_true})"
)
plt.title("Standard Subgradient Descent (No Filtering)")
plt.xlabel("Iteration (t)")
plt.ylabel("State x_i(t)")
plt.grid(True)
plt.legend()

# Plot Local Filtering DSD
plt.subplot(1, 2, 2)
for i in range(n_normal):
    plt.plot(history_lf[:, i], label=f"Node {i + 1} (θ={theta[i]})")
plt.axhline(
    x_star_true, color="black", linestyle="--", label=f"True Optimal ({x_star_true})"
)
plt.axhspan(1.0, 6.0, color="green", alpha=0.15, label="Convex Hull [1.0, 6.0]")
plt.title("Local Filtering (LF) Dynamics (F=1)")
plt.xlabel("Iteration (t)")
plt.ylabel("State x_i(t)")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

print(f"Final Consensus value under LF: {np.mean(history_lf[-1]):.4f}")
print(f"Distance to True Minimizer: {abs(np.mean(history_lf[-1]) - x_star_true):.4f}")
