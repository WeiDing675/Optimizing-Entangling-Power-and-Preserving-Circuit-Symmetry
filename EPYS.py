# EP histogram with background bands (self-contained)
# - Computes EP distributions for 1-axis / 2-axis / 3-axis Cartan gates
# - Adds shaded background bands for low/mid/high EP
# - Saves figure to ep_cartan_hist_shaded.png

import numpy as np, matplotlib.pyplot as plt

# ---------- Two-qubit utilities ----------
X = np.array([[0,1],[1,0]], complex)
Y = np.array([[0,-1j],[1j,0]], complex)
Z = np.array([[1,0],[0,-1]], complex)
def kron(a,b): return np.kron(a,b)
XX, YY, ZZ = kron(X,X), kron(Y,Y), kron(Z,Z)
I4 = np.eye(4, dtype=complex)

def ising(alpha, theta):
    Sigma = {"XX": XX, "YY": YY, "ZZ": ZZ}[alpha]
    c, s = np.cos(theta), np.sin(theta)
    return c*I4 - 1j*s*Sigma

def U_cartan(a,b,c):
    # XX, YY, ZZ commute, so factorization is exact
    return ising("XX", a) @ ising("YY", b) @ ising("ZZ", c)

def random_qubit(rng):
    v = rng.normal(size=2) + 1j*rng.normal(size=2)
    return v/np.linalg.norm(v)

def EP_numeric(U, n_states=384, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_states):
        a = random_qubit(rng); b = random_qubit(rng)
        out = U @ np.kron(a,b)
        mat = out.reshape(2,2)
        rhoA = mat @ mat.conj().T
        vals.append(1 - np.trace(rhoA @ rhoA).real)
    return float(np.mean(vals))

def sample_distribution(mode, n_gates=250, n_states=384, seed=1):
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n_gates):
        if mode == "1-axis":
            a = rng.uniform(0, np.pi/2); b = 0.0; c = 0.0
        elif mode == "2-axis":
            a = rng.uniform(0, np.pi/2); b = rng.uniform(0, np.pi/2); c = 0.0
        elif mode == "3-axis":
            a = rng.uniform(0, np.pi/2); b = rng.uniform(0, np.pi/2); c = rng.uniform(0, np.pi/2)
        U = U_cartan(a,b,c)
        eps.append(EP_numeric(U, n_states=n_states, seed=rng.integers(1e9)))
    return np.array(eps)

# ---------- Compute distributions ----------
modes = ["1-axis", "2-axis", "3-axis"]
dists = {m: sample_distribution(m, n_gates=250, n_states=384, seed=123) for m in modes}

# ---------- Plot with background shading ----------
plt.figure(figsize=(7.6, 4.6), dpi=140)
ax = plt.gca()

# Background bands (low/mid/high entangling power)
EP_MAX = 2/9.0
ax.axvspan(0.00, 0.10, color="#f5f5f5")      # low
ax.axvspan(0.10, 0.20, color="#eaefff")      # mid
ax.axvspan(0.20, EP_MAX, color="#e8fff0")    # high (near-optimal)
ax.axvline(EP_MAX, linestyle="--", linewidth=1.5, color="#555555")  # theoretical max

# Histograms
bins = np.linspace(0, 0.24, 40)
for m in modes:
    ax.hist(dists[m], bins=bins, histtype='step', linewidth=2.0,
            label=f"{m} (n={len(dists[m])})", density=True)

ax.set_xlabel("EP (avg. linear entropy)")
ax.set_ylabel("Density")
ax.set_title("EP distribution under random Cartan angles (with shaded bands)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
ax.set_xlim(0, 0.24)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig("ep_cartan_hist_shaded.png", bbox_inches="tight")
print("Saved to ep_cartan_hist_shaded.png")
