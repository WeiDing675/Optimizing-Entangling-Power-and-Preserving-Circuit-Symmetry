import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math, random, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as ssim
import pennylane as qml

# --------------------------
# 0. 全局设置
# --------------------------
image_size = 8
batch_size = 1
lrG, lrD = 0.3, 0.01
num_iter = 800
n_qubits = 4
q_depth = 6
n_generators = 4
DEVICE = torch.device("cpu")

# 消融：七种门集（顺序决定跑的顺序/命名）
ABLATIONS = [
    {"name": "XX",         "XX": True,  "YY": False, "ZZ": False},
    {"name": "YY",         "XX": False, "YY": True,  "ZZ": False},
    {"name": "ZZ",         "XX": False, "YY": False, "ZZ": True },
    {"name": "XX+YY",      "XX": True,  "YY": True,  "ZZ": False},
    {"name": "XX+ZZ",      "XX": True,  "YY": False, "ZZ": True },
    {"name": "YY+ZZ",      "XX": False, "YY": True,  "ZZ": True },
    {"name": "XX+YY+ZZ",   "XX": True,  "YY": True,  "ZZ": True },
]
SEEDS = [42]  # 可改为 [42, 95, 123] 做多种子均值

# --------------------------
# 1. 数据
# --------------------------
seed = 42
torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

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
        self.csv_file = csv_file; self.transform = transform
        df = pd.read_csv(self.csv_file, header=None)
        self.df = df.loc[df.iloc[:, -1] == label]

    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        image = self.df.iloc[idx, :-1] / 16.0
        image = np.array(image).astype(np.float32).reshape(image_size, image_size)
        if self.transform: image = self.transform(image)
        return image, 0

transform = transforms.Compose([transforms.ToTensor()])
dataset = DigitsDataset(csv_file=csv_file, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# --------------------------
# 2. 判别器
# --------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(image_size * image_size, 64), nn.ReLU(),
            nn.Linear(64, 16), nn.ReLU(),
            nn.Linear(16, 1), nn.Sigmoid(),
        )
    def forward(self, x): return self.model(x)

# --------------------------
# 3. 量子设备
# --------------------------
try:
    dev = qml.device("lightning.gpu", wires=n_qubits)
except Exception:
    print("Warning: lightning.gpu not available, falling back to default.qubit")
    dev = qml.device("default.qubit", wires=n_qubits)

# --------------------------
# 4. 门集适配：按 mask 选择 Ising 门（参数量对齐：一个 θ_e 共享）
# --------------------------
def apply_ising_block(mask, theta, wires_pair):
    i, j = wires_pair
    if mask["XX"]: qml.IsingXX(theta, wires=[i, j])
    if mask["YY"]: qml.IsingYY(theta, wires=[i, j])
    if mask["ZZ"]: qml.IsingZZ(theta, wires=[i, j])

@qml.qnode(dev, diff_method="parameter-shift")
def quantum_circuit(noise, weights, mask):
    # noise: [n_qubits]  ; weights: 长度固定 18 （与你原脚本一致）
    # 其中 weights[6] 与 weights[11] 我们作为两段 entangling 共享角度 θ_e
    for i in range(n_qubits):
        qml.RY(noise[i], wires=i)

    for layer in range(q_depth):
        if layer == 2:
            for y in range(n_qubits):
                qml.RY(weights[7 + y], wires=y)
                qml.RX(weights[7 + y], wires=y)
                qml.RZ(weights[7 + y], wires=y)
            for y in range(n_qubits - 1):
                qml.CZ(wires=[y, y + 1])
        elif layer == 3:
            # 共享耦合角 weights[11]，应用所选的 Ising 门
            for y in range(1, n_qubits - 1, 3):
                apply_ising_block(mask, weights[11], (y, y + 1))
        elif layer == 4:
            for y in range(1, 3):
                qml.RY(weights[11 + y], wires=y)
                qml.RX(weights[11 + y], wires=y)
                qml.RZ(weights[11 + y], wires=y)
            for y in range(n_qubits - 1):
                qml.CZ(wires=[y, y + 1])
        elif layer == 5:
            for y in range(n_qubits):
                qml.RY(weights[14 + y], wires=y)
                qml.RX(weights[14 + y], wires=y)
                qml.RZ(weights[14 + y], wires=y)
            for y in range(n_qubits - 1):
                qml.CZ(wires=[y, y + 1])
        elif layer == 0:
            for y in range(n_qubits):
                if y in range(0, 2):
                    qml.U3(*weights[:3], wires=y)
                else:
                    qml.U3(*weights[3:6], wires=y)
        else:
            # 共享耦合角 weights[6]
            for y in range(0, n_qubits - 1, 2):
                apply_ising_block(mask, weights[6], (y, y + 1))

    return qml.probs(wires=list(range(n_qubits)))

def partial_measure(noise, weights, mask):
    probs = quantum_circuit(noise, weights, mask)
    probs = probs[: (2 ** n_qubits)]
    probs = probs / torch.sum(probs)
    probs = probs / torch.max(probs)
    return probs

class PatchQuantumGenerator(nn.Module):
    def __init__(self, n_generators, mask, q_delta=1.0):
        super().__init__()
        self.q_params = nn.ParameterList(
            [nn.Parameter(q_delta * torch.rand(18), requires_grad=True) for _ in range(n_generators)]
        )
        self.n_generators = n_generators
        self.mask = mask

    def forward(self, x):
        patch_size = 2 ** n_qubits
        images = torch.Tensor(x.size(0), 0).to(DEVICE)
        for params in self.q_params:
            patches = torch.Tensor(0, patch_size).to(DEVICE)
            for elem in x:
                q_out = partial_measure(elem, params, self.mask).float().unsqueeze(0)
                patches = torch.cat((patches, q_out))
            images = torch.cat((images, patches), 1)
        return images

# --------------------------
# 5. 指标
# --------------------------
def compute_kl_divergence(real, fake, eps=1e-10):
    real_prob = torch.softmax(real, dim=1)
    fake_prob = torch.softmax(fake, dim=1)
    kl = torch.sum(real_prob * torch.log((real_prob + eps) / (fake_prob + eps)), dim=1)
    return torch.mean(kl)

def compute_sc_score(real, fake):
    batch_size = real.shape[0]; scores = []
    for i in range(batch_size):
        r = real[i].cpu().detach().numpy().reshape(image_size, image_size)
        f = fake[i].cpu().detach().numpy().reshape(image_size, image_size)
        s = ssim(r, f, data_range=f.max() - f.min())
        scores.append(s)
    return float(np.mean(scores))

# --------------------------
# 6. 训练与消融主循环
# --------------------------
def run_one_ablation(mask, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

    D = Discriminator().to(DEVICE)
    G = PatchQuantumGenerator(n_generators, mask).to(DEVICE)

    optD = optim.SGD(D.parameters(), lr=lrD)
    optG = optim.SGD(G.parameters(), lr=lrG)
    criterion = nn.BCELoss()

    real_labels = torch.full((batch_size,), 1.0, dtype=torch.float, device=DEVICE)
    fake_labels = torch.full((batch_size,), 0.0, dtype=torch.float, device=DEVICE)
    fixed_noise = torch.rand(8, n_qubits, device=DEVICE) * math.pi / 2

    counter = 0
    final_log = {}

    while True:
        for i, (data, _) in enumerate(dataloader):
            data = data.reshape(-1, image_size * image_size)
            real_data = data.to(DEVICE)
            noise = torch.rand(batch_size, n_qubits, device=DEVICE) * math.pi / 2
            fake_data = G(noise)

            # D
            D.zero_grad()
            out_real = D(real_data).view(-1)
            out_fake = D(fake_data.detach()).view(-1)
            errD = (criterion(out_real, real_labels) + criterion(out_fake, fake_labels)) / 2
            errD.backward(); optD.step()

            # G
            G.zero_grad()
            out_fake = D(fake_data).view(-1)
            errG = criterion(out_fake, real_labels)
            errG.backward(); optG.step()

            with torch.no_grad():
                KL = compute_kl_divergence(real_data, fake_data)
                SC = compute_sc_score(real_data, fake_data)

            counter += 1
            if counter % 50 == 0:
                print(f"[{mask['name']:^9}] Iter {counter:4d} | D {errD.item():.3f} | G {errG.item():.3f} | KL {KL:.3f} | SC {SC:.3f}")

            if counter == num_iter:
                final_log = {"D": float(errD.item()), "G": float(errG.item()),
                             "KL": float(KL), "SC": float(SC)}
                return final_log

def run_all():
    all_records = []
    for abl in ABLATIONS:
        name = abl["name"]
        per_seed = []
        for sd in SEEDS:
            rec = run_one_ablation(abl, sd)
            rec["name"] = name; rec["seed"] = sd
            per_seed.append(rec); all_records.append(rec)
        # 种子聚合
        if len(SEEDS) > 1:
            df = pd.DataFrame(per_seed)
            mean = df[["D","G","KL","SC"]].mean()
            std  = df[["D","G","KL","SC"]].std(ddof=1)
            print(f"\n=== [{name}] mean±std over {len(SEEDS)} seeds ===")
            print(f"D  {mean['D']:.3f} ± {std['D']:.3f} | G {mean['G']:.3f} ± {std['G']:.3f} | "
                  f"KL {mean['KL']:.3f} ± {std['KL']:.3f} | SC {mean['SC']:.3f} ± {std['SC']:.3f}\n")

    # 汇总表
    df_all = pd.DataFrame(all_records)
    # 若单种子，直接显示最终值；多种子再聚合一份
    print("\n===== Final per-run results =====")
    print(df_all[["name","seed","D","G","KL","SC"]].to_string(index=False))

    if len(SEEDS) > 1:
        df_sum = df_all.groupby("name")[["D","G","KL","SC"]].agg(["mean","std"])
        print("\n===== Summary (mean±std across seeds) =====")
        print(df_sum)

if __name__ == "__main__":
    run_all()
