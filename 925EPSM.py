# -*- coding: utf-8 -*-
"""
EP(θ) for Ising-type two-qubit blocks Uα(θ) = exp(-i θ σα ⊗ σα)
- α ∈ {X, Y, Z}
- θ ∈ [0, π]
- Entangling Power defined as E_{|ψA>⊗|ψB>} [ 1 - Tr( (Tr_B(|ψ'> <ψ'|))^2 ) ]
Outputs:
  - CSV  : ep_theta_sweep.csv
  - Plot : ep_theta_sweep.png
Author: you
"""

import numpy as np
import csv
import os
import matplotlib.pyplot as plt

# -----------------------------
# Reproducibility
# -----------------------------
SEED = 42
rng = np.random.default_rng(SEED)

# -----------------------------
# Pauli & helpers
# -----------------------------
I2 = np.eye(2, dtype=complex)
PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}

def kron2(a, b):
    return np.kron(a, b)

def two_qubit_unitary(alpha: str, theta: float) -> np.ndarray:
    """
    U = exp(-i θ (σ_α ⊗ σ_α)) = cosθ * I4 - i sinθ * (σ_α ⊗ σ_α)
    """
    sigma = PAULI[alpha]
    Sigma = kron2(sigma, sigma)
    I4 = np.eye(4, dtype=complex)
    c, s = np.cos(theta), np.sin(theta)
    return c * I4 - 1j * s * Sigma

def random_qubit_state(rng: np.random.Generator) -> np.ndarray:
    """
    Haar-random single-qubit |ψ> via complex normal (Ginibre) & normalize
    """
    v = rng.normal(size=2) + 1j * rng.normal(size=2)
    v = v / np.linalg.norm(v)
    return v

def partial_trace_B_of_pure(psi2: np.ndarray) -> np.ndarray:
    """
    For pure 2-qubit state |ψ> (shape=(4,)), return ρ_A = Tr_B(|ψ><ψ|)
    Efficient block method without forming 4x4 density explicitly.
    Let |ψ> be indexed as ψ[a,b], a,b ∈ {0,1}.
    ρ_A[a,a'] = ∑_b ψ[a,b] ψ*[a',b]
    """
    # reshape to 2x2: rows=a∈{0,1}, cols=b∈{0,1}
    psi = psi2.reshape(2, 2)
    # ρ_A = psi @ psi^† over axis b
    rhoA = psi @ psi.conj().T
    return rhoA

def linear_entropy(rho: np.ndarray) -> float:
    return float(1.0 - np.trace(rho @ rho).real)

def estimate_EP(U: np.ndarray, n_samples: int, rng: np.random.Generator) -> tuple[float, float]:
    """
    Monte-Carlo estimate of EP(U) with linear entropy.
    Returns (mean, standard_error)
    """
    vals = np.empty(n_samples, dtype=float)
    for i in range(n_samples):
        psiA = random_qubit_state(rng)
        psiB = random_qubit_state(rng)
        psi0 = kron2(psiA, psiB)               # |ψA> ⊗ |ψB|
        psi1 = U @ psi0                         # |ψ'>
        rhoA = partial_trace_B_of_pure(psi1)    # Tr_B(|ψ'><ψ'|)
        vals[i] = linear_entropy(rhoA)
    mu = float(vals.mean())
    se = float(vals.std(ddof=1) / np.sqrt(n_samples))
    return mu, se

# -----------------------------
# Sweep config
# -----------------------------
thetas = np.linspace(0.0, np.pi, 181)  # 0..π, step 1°
ALPHAS = ["X", "Y", "Z"]
N_SAMPLES = 1024    # Monte-Carlo per θ（可根据速度/精度权衡调整）
OUT_CSV = "ep_theta_sweep.csv"
OUT_PNG = "ep_theta_sweep.png"

# -----------------------------
# Main sweep + save CSV
# -----------------------------
rows = []
print(f"[Info] Seed={SEED} | samples/θ={N_SAMPLES} | grid={len(thetas)}")

for alpha in ALPHAS:
    print(f"[Run] α = {alpha}")
    for th in thetas:
        U = two_qubit_unitary(alpha, th)
        mu, se = estimate_EP(U, N_SAMPLES, rng)
        rows.append(dict(alpha=alpha, theta=float(th), ep_mean=mu, ep_se=se,
                         n_samples=N_SAMPLES, seed=SEED))

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["alpha", "theta", "ep_mean", "ep_se", "n_samples", "seed"])
    w.writeheader()
    w.writerows(rows)
print(f"[OK] CSV saved -> {os.path.abspath(OUT_CSV)}")

# -----------------------------
# Plot
# -----------------------------
# 整理曲线
by_alpha = {a: {"theta": [], "mu": [], "se": []} for a in ALPHAS}
for r in rows:
    by_alpha[r["alpha"]]["theta"].append(r["theta"])
    by_alpha[r["alpha"]]["mu"].append(r["ep_mean"])
    by_alpha[r["alpha"]]["se"].append(r["ep_se"])

plt.figure(figsize=(7.2, 4.2), dpi=130)
for a in ALPHAS:
    th = np.array(by_alpha[a]["theta"])
    mu = np.array(by_alpha[a]["mu"])
    se = np.array(by_alpha[a]["se"])
    plt.plot(th, mu, label=f"EP(θ)  @ {a}{a}")
    plt.fill_between(th, mu - se, mu + se, alpha=0.2)

plt.xlabel(r"$\theta$")
plt.ylabel("EP (avg. linear entropy)")
plt.xlim(0, np.pi)
plt.tight_layout()
plt.legend()
plt.title("Entangling Power of Ising-type Two-Qubit Blocks")
plt.savefig(OUT_PNG, bbox_inches="tight")
print(f"[OK] Plot saved -> {os.path.abspath(OUT_PNG)}")
plt.close()
