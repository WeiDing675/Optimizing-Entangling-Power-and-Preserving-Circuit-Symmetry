import os

# 允许重复加载 OpenMP 运行时（仅 workaround）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math
import random
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pennylane as qml

# Pytorch imports
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

# 结构相似性
from skimage.metrics import structural_similarity as ssim

# --------------------------
# 0) 选择仅保留的 Ising 门类型：'XX' / 'YY' / 'ZZ'
# --------------------------
MODE = 'ZZ'   # ←←← 改这里：'XX' 或 'YY' 或 'ZZ'

# --------------------------
# 1. 随机种子
# --------------------------
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# --------------------------
# 2. 下载 optdigits.tra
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
# 3. 数据集（取 label=0）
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
        image = self.df.iloc[idx, :-1] / 16.0
        image = np.array(image).astype(np.float32).reshape(8, 8)
        if self.transform:
            image = self.transform(image)
        return image, 0

image_size = 8
batch_size = 1

transform = transforms.Compose([transforms.ToTensor()])
dataset = DigitsDataset(csv_file=csv_file, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# 可视化
plt.figure(figsize=(8, 2))
for i in range(8):
    image = dataset[i][0].reshape(image_size, image_size)
    plt.subplot(1, 8, i + 1)
    plt.axis('off')
    plt.imshow(image.numpy(), cmap='gray')
plt.show()

# --------------------------
# 4. 判别器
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
# 5. 量子电路与生成器
# --------------------------
n_qubits = 4
q_depth = 6
n_generators = 4

try:
    dev = qml.device("lightning.gpu", wires=n_qubits)
except Exception as e:
    print("Warning: lightning.gpu not available, falling back to default.qubit")
    dev = qml.device("default.qubit", wires=n_qubits)

# —— 新增：只保留单一 Ising 门的封装 —— #
def apply_single_ising(theta, wires):
    if MODE == 'XX':
        qml.IsingXX(theta, wires=wires)
    elif MODE == 'YY':
        qml.IsingYY(theta, wires=wires)
    elif MODE == 'ZZ':
        qml.IsingZZ(theta, wires=wires)
    else:
        raise ValueError("MODE 必须是 'XX' / 'YY' / 'ZZ' 之一")

# 用 torch 接口，保证梯度能从 Torch 优化器回传
@qml.qnode(dev, interface="torch", diff_method="parameter-shift")
def quantum_circuit(noise, weights):
    for i in range(n_qubits):
        qml.RY(noise[i], wires=i)

    for i in range(q_depth):
        if i == 2:
            for y in range(n_qubits):
                qml.RY(weights[7 + y], wires=y)
                qml.RX(weights[7 + y], wires=y)
                qml.RZ(weights[7 + y], wires=y)
            for y in range(n_qubits - 1):
                qml.CZ(wires=[y, y + 1])
        elif i == 3:
            # 只保留单一 Ising：作用在 (1,2)
            for y in range(1, n_qubits - 1, 3):
                apply_single_ising(weights[11], [y, y + 1])
        elif i == 4:
            for y in range(1, 3):
                qml.RY(weights[11 + y], wires=y)
                qml.RX(weights[11 + y], wires=y)
                qml.RZ(weights[11 + y], wires=y)
            for y in range(n_qubits - 1):
                qml.CZ(wires=[y, y + 1])
        elif i == 5:
            for y in range(n_qubits):
                qml.RY(weights[14 + y], wires=y)
                qml.RX(weights[14 + y], wires=y)
                qml.RZ(weights[14 + y], wires=y)
            for y in range(n_qubits - 1):
                qml.CZ(wires=[y, y + 1])
        elif i == 0:
            for y in range(n_qubits):
                if y in range(0, 2):
                    qml.U3(*weights[:3], wires=y)
                else:
                    qml.U3(*weights[3:6], wires=y)
        else:
            # i==1 分支（你的原 else）：仅保留单一 Ising，作用在 (0,1) 与 (2,3)
            for y in range(0, n_qubits - 1, 2):
                apply_single_ising(weights[6], [y, y + 1])

    return qml.probs(wires=list(range(n_qubits)))

def partial_measure(noise, weights):
    probs = quantum_circuit(noise, weights)
    probs_given0 = probs[: (2 ** n_qubits)]
    probs_given0 = probs_given0 / torch.sum(probs)
    probs_given = probs_given0 / torch.max(probs_given0)
    return probs_given

class PatchQuantumGenerator(nn.Module):
    def __init__(self, n_generators, q_delta=1):
        super().__init__()
        self.q_params = nn.ParameterList(
            [nn.Parameter(q_delta * torch.rand(18), requires_grad=True) for _ in range(n_generators)]
        )
        self.n_generators = n_generators

    def forward(self, x):
        patch_size = 2 ** n_qubits
        images = torch.tensor([], device=device)
        for params in self.q_params:
            patches = torch.tensor([], device=device).reshape(0, patch_size)
            for elem in x:
                q_out = partial_measure(elem, params).float().unsqueeze(0)
                patches = torch.cat((patches, q_out))
            images = torch.cat((images, patches), 1)
        return images

# --------------------------
# 6. KL & SC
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
        s = ssim(real_img, fake_img, data_range=(fake_img.max() - fake_img.min() + 1e-8))
        scores.append(s)
    return np.mean(scores)

# --------------------------
# 7. 初始化网络与优化器
# --------------------------
lrG = 0.3
lrD = 0.01
num_iter = 800

device = torch.device("cpu")
discriminator = Discriminator().to(device)
generator = PatchQuantumGenerator(n_generators).to(device)

criterion = nn.BCELoss()
optD = optim.SGD(discriminator.parameters(), lr=lrD)
optG = optim.SGD(generator.parameters(), lr=lrG)

real_labels = torch.full((batch_size,), 1.0, dtype=torch.float, device=device)
fake_labels = torch.full((batch_size,), 0.0, dtype=torch.float, device=device)
fixed_noise = torch.rand(8, n_qubits, device=device) * math.pi / 2

# --------------------------
# 8. 训练
# --------------------------
counter = 0
results = []

while True:
    for i, (data, _) in enumerate(dataloader):
        data = data.reshape(-1, image_size * image_size)
        real_data = data.to(device)
        noise = torch.rand(batch_size, n_qubits, device=device) * math.pi / 2
        fake_data = generator(noise)

        # 判别器
        discriminator.zero_grad()
        outD_real = discriminator(real_data).view(-1)
        outD_fake = discriminator(fake_data.detach()).view(-1)
        errD_real = criterion(outD_real, real_labels)
        errD_fake = criterion(outD_fake, fake_labels)
        errD = (errD_real + errD_fake) / 2
        errD.backward()
        optD.step()

        # 生成器
        generator.zero_grad()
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
            print(f"[{MODE}] Iter: {counter}, D: {errD.item():.3f}, G: {errG.item():.3f}, KL: {kl_value:.3f}, SC: {sc_value:.3f}")
            test_images = generator(fixed_noise).view(8, 1, image_size, image_size).cpu().detach()
            if counter % 50 == 0:
                results.append(test_images)

        if counter == num_iter:
            break
    if counter == num_iter:
        break

# --------------------------
# 9. 可视化
# --------------------------
fig = plt.figure(figsize=(10, 5))
outer = gridspec.GridSpec(5, 2, wspace=0.1)
for i, images in enumerate(results):
    inner = gridspec.GridSpecFromSubplotSpec(1, images.size(0), subplot_spec=outer[i])
    images = torch.squeeze(images, dim=1)
    for j, im in enumerate(images):
        ax = plt.Subplot(fig, inner[j])
        ax.imshow(im.numpy(), cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
        if j == 0:
            ax.set_title(f'[{MODE}] Iter {50 + i * 50}', loc='left')
        fig.add_subplot(ax)
plt.show()
