import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math, random, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import pennylane as qml

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as ssim

# 统一默认 dtype 到 float32，避免 Double/Float 混用
torch.set_default_dtype(torch.float32)

# =========================
# 1) 随机种子
# =========================
def set_seed(seed=42):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
set_seed(42)

# =========================
# 2) 数据
# =========================
data_dir = "./data"; os.makedirs(data_dir, exist_ok=True)
dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra"
local_file = os.path.join(data_dir, "optdigits.tra")
if not os.path.isfile(local_file):
    print("正在下载 optdigits.tra 数据集...")
    urllib.request.urlretrieve(dataset_url, local_file)
    print("下载完成！")
csv_file = local_file

class DigitsDataset(Dataset):
    def __init__(self, csv_file, label=0, transform=None):
        self.transform = transform
        df = pd.read_csv(csv_file, header=None)
        self.df = df.loc[df.iloc[:, -1] == label].reset_index(drop=True)

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        # 强制 float32
        image = self.df.iloc[idx, :-1].to_numpy(dtype=np.float32)/16.0
        image = image.reshape(8,8)
        if self.transform: image = self.transform(image)   # -> [1,8,8] (float32)
        return image, 0

image_size = 8
batch_size = 1
transform = transforms.Compose([transforms.ToTensor()])
dataset = DigitsDataset(csv_file=csv_file, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# =========================
# 3) 判别器
# =========================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(image_size*image_size, 64), nn.ReLU(),
            nn.Linear(64, 16), nn.ReLU(),
            nn.Linear(16, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.model(x)

# =========================
# 4) 量子电路（4 比特；带门集掩码）
# =========================
n_qubits = 4
q_depth = 6
n_generators = 4

try:
    dev = qml.device("lightning.gpu", wires=n_qubits)
except Exception:
    print("Warning: lightning.gpu not available, falling back to default.qubit")
    dev = qml.device("default.qubit", wires=n_qubits)

# 门集掩码: (use_xx, use_yy, use_zz)
GATE_MASK = (True, True, True)  # ALL

# EP 正则超参数
EP_TARGET = 0.20
EP_LAMBDA_MAX = 0.01
EP_WARMUP_ITERS = 200
EP_SAMPLES = 120

def apply_ising_pair(theta, w0, w1, mask):
    use_xx, use_yy, use_zz = mask
    if use_xx: qml.IsingXX(theta, wires=[w0, w1])
    if use_yy: qml.IsingYY(theta, wires=[w0, w1])
    if use_zz: qml.IsingZZ(theta, wires=[w0, w1])

@qml.qnode(dev, interface="torch", diff_method="parameter-shift")
def quantum_circuit(noise, weights, mask=GATE_MASK):
    # noise, weights 皆为 torch.float32（已在上游设置）
    for i in range(n_qubits):
        qml.RY(noise[i], wires=i)

    for i in range(q_depth):
        if i == 2:
            for y in range(n_qubits):
                qml.RY(weights[7+y], wires=y)
                qml.RX(weights[7+y], wires=y)
                qml.RZ(weights[7+y], wires=y)
            for y in range(n_qubits-1):
                qml.CZ(wires=[y, y+1])

        elif i == 3:
            for y in range(1, n_qubits-1, 3):
                apply_ising_pair(weights[11], y, y+1, mask)

        elif i == 4:
            for y in range(1,3):
                qml.RY(weights[11+y], wires=y)
                qml.RX(weights[11+y], wires=y)
                qml.RZ(weights[11+y], wires=y)
            for y in range(n_qubits-1):
                qml.CZ(wires=[y, y+1])

        elif i == 5:
            for y in range(n_qubits):
                qml.RY(weights[14+y], wires=y)
                qml.RX(weights[14+y], wires=y)
                qml.RZ(weights[14+y], wires=y)
            for y in range(n_qubits-1):
                qml.CZ(wires=[y, y+1])

        elif i == 0:
            for y in range(n_qubits):
                if y in range(0,2):
                    qml.U3(*weights[:3], wires=y)
                else:
                    qml.U3(*weights[3:6], wires=y)
        else:
            for y in range(0, n_qubits-1, 2):
                apply_ising_pair(weights[6], y, y+1, mask)

    # 注意：PennyLane 常返回 float64，这里下游统一到 float32
    return qml.probs(wires=list(range(n_qubits)))  # torch tensor

def partial_measure(noise, weights, mask=GATE_MASK):
    probs = quantum_circuit(noise, weights, mask=mask)
    # 统一到 float32，防止后续与判别器（float32）不匹配
    probs = probs.to(dtype=torch.float32)
    denom = torch.clamp(probs.sum(), min=1e-12)
    probs_given0 = probs / denom
    maxv = torch.clamp(probs_given0.max(), min=1e-12)
    probs_given = probs_given0 / maxv
    return probs_given  # [16], float32

class PatchQuantumGenerator(nn.Module):
    def __init__(self, n_generators, q_delta=1.0, mask=GATE_MASK):
        super().__init__()
        self.q_params = nn.ParameterList(
            [nn.Parameter(q_delta*torch.rand(18, dtype=torch.float32), requires_grad=True)
             for _ in range(n_generators)]
        )
        with torch.no_grad():
            for p in self.q_params:
                p[6]  = (math.pi/3) + 0.03*torch.randn((), dtype=torch.float32)
                p[11] = (math.pi/3) + 0.03*torch.randn((), dtype=torch.float32)
        self.n_generators = n_generators
        self.mask = mask

    def forward(self, x):
        # x: [B, n_qubits] float32
        B = x.size(0)
        per_patch = []  # list of [B,16] float32
        for params in self.q_params:
            rows = []
            for i in range(B):
                q_out = partial_measure(x[i], params, mask=self.mask)  # [16] float32
                rows.append(q_out.unsqueeze(0))
            per_patch.append(torch.cat(rows, dim=0))  # [B,16]
        images = torch.cat(per_patch, dim=1)         # [B,64] float32
        return images

# =========================
# 5) KL / SSIM
# =========================
def compute_kl_divergence(real, fake, eps=1e-10):
    real_prob = torch.softmax(real, dim=1)
    fake_prob = torch.softmax(fake, dim=1)
    kl = torch.sum(real_prob * torch.log((real_prob + eps)/(fake_prob + eps)), dim=1)
    return torch.mean(kl)

def compute_sc_score(real, fake):
    batch_size = real.shape[0]; scores = []
    for i in range(batch_size):
        r = real[i].detach().cpu().numpy().reshape(image_size, image_size)
        f = fake[i].detach().cpu().numpy().reshape(image_size, image_size)
        dr = (f.max()-f.min()) if (f.max()>f.min()) else 1.0
        s = ssim(r, f, data_range=dr, win_size=5)
        scores.append(float(s))
    return float(np.mean(scores))

# =========================
# 6) —— EP 工具（两比特门级）——
# =========================
def _random_bloch_state():
    u, v = np.random.rand(), np.random.rand()
    theta = 2*np.arccos(np.sqrt(u)); phi = 2*np.pi*v
    return np.array([np.cos(theta/2), np.exp(1j*phi)*np.sin(theta/2)], dtype=np.complex128)

def _purity(rho): return float(np.real(np.trace(rho @ rho)))

def _reduced_dm(state, keep=0):
    psi = state.reshape(2, 2)
    return psi @ psi.conj().T if keep==0 else psi.conj().T @ psi

def ep_of_gate(gate_mask, theta, samples=EP_SAMPLES):
    def U_xx(t):
        c = np.cos(t/2); s = -1j*np.sin(t/2)
        return np.array([[c,0,0,s],[0,c,s,0],[0,s,c,0],[s,0,0,c]], dtype=np.complex128)
    def U_yy(t):
        c = np.cos(t/2); s = -1j*np.sin(t/2)
        return np.array([[c,0,0,-s],[0,c,s,0],[0,s,c,0],[-s,0,0,c]], dtype=np.complex128)
    def U_zz(t):
        e1 = np.exp(-1j*t/2); e2 = np.exp(1j*t/2)
        return np.diag([e1, e2, e2, e1]).astype(np.complex128)

    use_xx, use_yy, use_zz = gate_mask
    U = np.eye(4, dtype=np.complex128)
    if use_xx: U = U_xx(theta) @ U
    if use_yy: U = U_yy(theta) @ U
    if use_zz: U = U_zz(theta) @ U

    E_sum = 0.0
    for _ in range(samples):
        a, b = _random_bloch_state(), _random_bloch_state()
        out = U @ np.kron(a, b)
        rhoA = _reduced_dm(out, keep=0)
        p = _purity(rhoA)
        assert 0.5 - 1e-6 <= p <= 1.0 + 1e-6, f"Purity out of range: {p}"
        E_sum += (1.0 - p)
    return E_sum / samples

# =========================
# 7) 训练与消融
# =========================
EP_TARGET = float(EP_TARGET)  # 显式 Python float，避免 numpy float64 混入

def _ep_lambda(counter):
    if counter <= EP_WARMUP_ITERS: return 0.0
    t = (counter - EP_WARMUP_ITERS) / max(1, EP_WARMUP_ITERS)
    t = min(t, 1.0)
    return EP_LAMBDA_MAX * t

def train_one(mask, seed=42, num_iter=400, lrG=0.3, lrD=0.01):
    set_seed(seed)
    device = torch.device("cpu")

    disc = Discriminator().to(device)
    gen  = PatchQuantumGenerator(n_generators, mask=mask).to(device)

    criterion = nn.BCELoss()
    optD = optim.SGD(disc.parameters(), lr=lrD)
    optG = optim.SGD(gen.parameters(),  lr=lrG)

    real_labels = torch.full((batch_size,), 1.0, dtype=torch.float32, device=device)
    fake_labels = torch.full((batch_size,), 0.0, dtype=torch.float32, device=device)

    counter = 0
    log = []

    for _ in range(10**9):
        for data, _ in dataloader:
            # real: [B,1,8,8] -> [B,64] float32
            data = data.reshape(-1, image_size*image_size).to(device, dtype=torch.float32)

            # 量子输入噪声角度（float32）
            noise = torch.rand(batch_size, n_qubits, device=device, dtype=torch.float32) * (math.pi/2)

            # 生成假图 [B,64] float32
            fake = gen(noise)

            # ---- D ----
            disc.zero_grad()
            out_real = disc(data).view(-1)
            out_fake = disc(fake.detach()).view(-1)
            lossD = (criterion(out_real, real_labels) + criterion(out_fake, fake_labels)) / 2
            lossD.backward(); optD.step()

            # ---- G ----
            gen.zero_grad()
            out_fake2 = disc(fake).view(-1)
            lossG = criterion(out_fake2, real_labels)

            # EP 正则（暖启动+轻权重）
            with torch.no_grad():
                params0 = next(iter(gen.q_params)).detach().cpu().numpy().astype(np.float64)  # 给 numpy 侧 double 更稳
                theta6, theta11 = float(params0[6]), float(params0[11])
                ep6  = ep_of_gate(mask, theta6,  samples=EP_SAMPLES)
                ep11 = ep_of_gate(mask, theta11, samples=EP_SAMPLES)
                ep_avg = 0.5*(ep6 + ep11)
                lam = _ep_lambda(counter)

            if lam > 0.0:
                ep_reg = (ep_avg - EP_TARGET)**2
                lossG = lossG + lam * torch.tensor(ep_reg, dtype=torch.float32, device=device)

            lossG.backward(); optG.step()

            # Log
            with torch.no_grad():
                kl = compute_kl_divergence(data, fake)
                sc = compute_sc_score(data, fake)
                counter += 1
                if counter % 10 == 0:
                    print(f"[{mask} | seed {seed}] Iter {counter:4d} | "
                          f"D {lossD.item():.3f} | G {lossG.item():.3f} | "
                          f"KL {kl:.3f} | SSIM(w5) {sc:.3f} | "
                          f"EP(avg) {ep_avg:.3f} (EP6 {ep6:.3f}, EP11 {ep11:.3f}) | λ_ep {lam:.4f}")

                log.append((counter, float(lossD.item()), float(lossG.item()),
                            float(kl.item() if torch.is_tensor(kl) else kl), float(sc),
                            float(ep_avg), float(ep6), float(ep11), float(lam)))

                if counter >= num_iter:
                    return log

def run_ablation():
    configs = {
        "ALL":   (True, True, True),
        "XX":    (True, False, False),
        "YY":    (False, True, False),
        "ZZ":    (False, False, True),
        "XX+YY": (True, True, False),
        "XX+ZZ": (True, False, True),
        "YY+ZZ": (False, True, True),
        "NONE":  (False, False, False)
    }
    seeds = [42, 95, 521]
    summary = []

    for name, mask in configs.items():
        for s in seeds:
            log = train_one(mask, seed=s, num_iter=800, lrG=0.3, lrD=0.01)
            tail = [row for row in log if row[0] > 350]
            if len(tail)==0: tail = log[-5:]

            import numpy as np
            Dm  = np.mean([r[1] for r in tail])
            Gm  = np.mean([r[2] for r in tail])
            KLm = np.mean([r[3] for r in tail])
            SCm = np.mean([r[4] for r in tail])
            EPm = np.mean([r[5] for r in tail])
            summary.append([name, s, Dm, Gm, KLm, SCm, EPm])

    df = pd.DataFrame(summary, columns=["Gates","Seed","D","G","KL","SSIM(w5)","EP(avg)"])
    print("\n==== Ablation Summary (mean over seeds) ====\n",
          df.groupby("Gates")[["KL","SSIM(w5)","D","G","EP(avg)"]].mean().round(4))
    return df

if __name__ == "__main__":
    # 单配置
    # train_one((True,True,True), seed=42, num_iter=800, lrG=0.3, lrD=0.01)

    # 一键跑消融
    run_ablation()
