import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math, random, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pennylane as qml

# Torch
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

from skimage.metrics import structural_similarity as ssim

# --------------------------
# 1) Seed & dtype
# --------------------------
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
torch.set_default_dtype(torch.float32)   # ★ 统一默认 float32

# --------------------------
# 2) 下载 optdigits.tra
# --------------------------
data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)

dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra"
local_file = os.path.join(data_dir, "optdigits.tra")
if not os.path.isfile(local_file):
    print("正在下载 optdigits.tra 数据集...")
    urllib.request.urlretrieve(dataset_url, local_file)
    print("下载完成！")
csv_file = local_file

# --------------------------
# 3) Dataset（仅类别0）
# --------------------------
class DigitsDataset(Dataset):
    def __init__(self, csv_file, label=0, transform=None):
        self.csv_file = csv_file
        self.transform = transform
        self.df = self.filter_by_label(label)

    def filter_by_label(self, label):
        df = pd.read_csv(self.csv_file, header=None)
        df = df.loc[df.iloc[:, -1] == label]
        return df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        image = self.df.iloc[idx, :-1] / 16.0  # [0,1]
        image = np.array(image).astype(np.float32).reshape(8, 8)
        if self.transform:
            image = self.transform(image)
        return image, 0

image_size = 8
batch_size = 1
transform = transforms.Compose([transforms.ToTensor()])
dataset = DigitsDataset(csv_file=csv_file, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# 可视化部分样本
plt.figure(figsize=(8, 2))
show_n = min(8, len(dataset))
for i in range(show_n):
    image = dataset[i][0].reshape(image_size, image_size)
    plt.subplot(1, 8, i + 1); plt.axis('off'); plt.imshow(image.numpy(), cmap='gray')
plt.suptitle("Real samples (label=0)")
plt.show()

# --------------------------
# 4) 判别器
# --------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(image_size * image_size, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
    def forward(self, x):
        return self.model(x)

# --------------------------
# 5) 量子电路（仅两种 Ising 门）
# --------------------------
n_qubits = 4
q_depth  = 6
n_generators = 4

# 设备
try:
    dev = qml.device("lightning.gpu", wires=n_qubits)
except Exception:
    print("Warning: lightning.gpu not available, falling back to default.qubit")
    dev = qml.device("default.qubit", wires=n_qubits)

ISING_MAP = {
    "XX": qml.IsingXX,
    "YY": qml.IsingYY,
    "ZZ": qml.IsingZZ,
}

def make_qnode(ent_pairs):
    pairA, pairB = ent_pairs
    PairGateA = ISING_MAP[pairA]
    PairGateB = ISING_MAP[pairB]

    @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
    def circuit(noise, single_rot, theta_pair):
        # 噪声嵌入
        for i in range(n_qubits):
            qml.RY(noise[i], wires=i)
        # 多层结构
        for l in range(q_depth):
            # 单比特旋转
            for q in range(n_qubits):
                a, b, c = single_rot[l, q]
                qml.Rot(a, b, c, wires=q)
            # 邻接耦合
            thA = theta_pair[l, 0]
            thB = theta_pair[l, 1]
            for q in range(n_qubits - 1):
                PairGateA(thA, wires=[q, q + 1])
                PairGateB(thB, wires=[q, q + 1])
        return qml.probs(wires=list(range(n_qubits)))
    return circuit

def partial_measure(circuit, noise, single_rot, theta_pair):
    probs = circuit(noise, single_rot, theta_pair)
    probs = probs[: (2 ** n_qubits)]
    probs = probs / (probs.sum() + 1e-12)
    probs = probs / (probs.max() + 1e-12)
    return probs.float()   # ★ 保证 float32

class PatchQuantumGenerator(nn.Module):
    def __init__(self, n_generators, ent_pairs=("XX","YY"), q_delta=0.1):
        super().__init__()
        self.n_generators = n_generators
        self.ent_pairs = ent_pairs
        self.circuit = make_qnode(ent_pairs)

        # 量子参数：single_rot [L,Q,3], theta_pair [L,2]
        self.q_params = nn.ParameterList()
        for _ in range(n_generators):
            single_rot = nn.Parameter(q_delta * torch.randn(q_depth, n_qubits, 3, dtype=torch.float32))
            theta_pair = nn.Parameter(q_delta * torch.randn(q_depth, 2, dtype=torch.float32))
            self.q_params.append(nn.ParameterList([single_rot, theta_pair]))

    def forward(self, noise_batch):
        B = noise_batch.size(0)
        out_images = []
        for (single_rot, theta_pair) in self.q_params:
            patches = []
            for b in range(B):
                probs = partial_measure(
                    self.circuit,
                    noise_batch[b].float(),      # ★
                    single_rot.float(),          # ★
                    theta_pair.float()           # ★
                )
                patches.append(probs.unsqueeze(0))
            patches = torch.cat(patches, dim=0)  # [B, 2^nq]
            out_images.append(patches)
        images = torch.cat(out_images, dim=1)     # [B, n_gen*2^nq]
        return images.float()                      # ★

# --------------------------
# 6) 指标
# --------------------------
def compute_kl_divergence(real, fake, eps=1e-10):
    real_prob = torch.softmax(real, dim=1)
    fake_prob = torch.softmax(fake, dim=1)
    kl = torch.sum(real_prob * torch.log((real_prob + eps) / (fake_prob + eps)), dim=1)
    return torch.mean(kl)

def compute_sc_score(real, fake):
    batch_size = real.shape[0]
    scores = []
    for i in range(batch_size):
        real_img = real[i].detach().cpu().numpy().reshape(image_size, image_size)
        fake_img = fake[i].detach().cpu().numpy().reshape(image_size, image_size)
        rng = max(1e-6, float(fake_img.max() - fake_img.min()))
        s = ssim(real_img, fake_img, data_range=rng)
        scores.append(s)
    return float(np.mean(scores))

# --------------------------
# 7) 训练配置
# --------------------------
device = torch.device("cpu")
lrG, lrD = 0.3, 0.01
num_iter = 800
criterion = nn.BCELoss()

real_labels = torch.full((batch_size,), 1.0, dtype=torch.float32, device=device)
fake_labels = torch.full((batch_size,), 0.0, dtype=torch.float32, device=device)
fixed_noise = torch.rand(8, n_qubits, device=device, dtype=torch.float32) * math.pi / 2  # 可视化

# --------------------------
# 8) 消融组合
# --------------------------
ABLATIONS = [
    ("XX","YY"),
    ("XX","ZZ"),
    ("YY","ZZ"),
]

all_results = {}

for entA, entB in ABLATIONS:
    tag = f"{entA}+{entB}"
    print(f"\n========== Ablation: {tag} ==========")

    discriminator = Discriminator().to(device)
    generator = PatchQuantumGenerator(n_generators, ent_pairs=(entA, entB)).to(device)

    optD = optim.SGD(discriminator.parameters(), lr=lrD)
    optG = optim.SGD(generator.parameters(), lr=lrG)

    counter = 0
    images_seq, log_seq = [], []

    while True:
        for i, (data, _) in enumerate(dataloader):
            real_data = data.reshape(-1, image_size * image_size).to(device).float()
            noise = torch.rand(batch_size, n_qubits, device=device, dtype=torch.float32) * math.pi / 2
            fake_data = generator(noise).to(device).float()   # ★

            # 判别器
            discriminator.zero_grad(set_to_none=True)
            outD_real = discriminator(real_data).view(-1)
            outD_fake = discriminator(fake_data.detach()).view(-1)
            errD_real = criterion(outD_real, real_labels)
            errD_fake = criterion(outD_fake, fake_labels)
            errD = 0.5*(errD_real + errD_fake)
            errD.backward()
            optD.step()

            # 生成器
            generator.zero_grad(set_to_none=True)
            outD_fake = discriminator(fake_data).view(-1)
            errG = criterion(outD_fake, real_labels)
            errG.backward()
            optG.step()

            # 评估
            with torch.no_grad():
                kl_value = compute_kl_divergence(real_data, fake_data)
                sc_value = compute_sc_score(real_data, fake_data)

            counter += 1
            if counter % 10 == 0:
                print(f"[{tag}] Iter: {counter:4d} | D: {errD.item():.3f} | G: {errG.item():.3f} | KL: {kl_value:.3f} | SSIM: {sc_value:.3f}")
                test_images = generator(fixed_noise).view(8, 1, image_size, image_size).cpu().detach()
                if counter % 50 == 0:
                    images_seq.append(test_images)
                    log_seq.append((counter, float(errD.item()), float(errG.item()),
                                    float(kl_value.item()), float(sc_value)))

            if counter >= num_iter:
                break
        if counter >= num_iter:
            break

    all_results[tag] = {"images": images_seq, "logs": log_seq}

# --------------------------
# 9) 可视化生成样例
# --------------------------
for tag, pack in all_results.items():
    images_seq = pack["images"]
    if len(images_seq) == 0:
        print(f"[{tag}] 没有采样结果（可能 num_iter 太小）。")
        continue
    rows = min(5, len(images_seq))
    fig = plt.figure(figsize=(10, 2*rows))
    outer = gridspec.GridSpec(rows, 2, wspace=0.1)
    for i in range(rows):
        images = images_seq[i]
        inner = gridspec.GridSpecFromSubplotSpec(1, images.size(0), subplot_spec=outer[i])
        images = torch.squeeze(images, dim=1)
        for j, im in enumerate(images):
            ax = plt.Subplot(fig, inner[j])
            ax.imshow(im.numpy(), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_title(f'{tag} | Iter {50 + i*50}', loc='left', fontsize=9)
            fig.add_subplot(ax)
    plt.suptitle(f"Generated samples — {tag}")
    plt.show()

# --------------------------
# 10) 指标曲线对比（SSIM / KL）
# --------------------------
plt.figure(figsize=(8, 4))
for tag, pack in all_results.items():
    its = [x[0] for x in pack["logs"]]
    ss  = [x[4] for x in pack["logs"]]
    if len(its) > 0:
        plt.plot(its, ss, label=f"{tag}")
plt.xlabel("Iteration"); plt.ylabel("SSIM (avg)")
plt.title("SSIM vs Iteration (ablation)")
plt.legend(); plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(8, 4))
for tag, pack in all_results.items():
    its = [x[0] for x in pack["logs"]]
    kl  = [x[3] for x in pack["logs"]]
    if len(its) > 0:
        plt.plot(its, kl, label=f"{tag}")
plt.xlabel("Iteration"); plt.ylabel("KL(P||Q)")
plt.title("KL vs Iteration (ablation)")
plt.legend(); plt.grid(alpha=0.3)
plt.show()
