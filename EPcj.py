import os
# 允许重复加载 OpenMP 运行时（仅 workaround）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math
import random
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.utils import make_grid  # 用于把每组 8 张拼成一条
from torch.utils.data import Dataset, DataLoader

import pennylane as qml
from skimage.metrics import structural_similarity as ssim

# ========================== 新增：EP 估计 & 记录工具 ==========================
# - 估计两比特层的纠缠能力（平均线性熵）
# - 记录每K步所有“层”的EP到CSV
# - 训练结束自动画热图
class EPTools:
    def __init__(self, csv_path="logs/ep/ep_layer_log.csv", n_mc=128, seed=123):
        self.csv_path = csv_path
        self.n_mc = n_mc
        self.seed = seed
        self._f = self._writer = None
        self._header = ["iter", "L0_U3", "L1_Ising(theta=w[6])", "L2_CZ", "L3_Ising(theta=w[11])", "L4_CZ", "L5_CZ"]
        self._dev2 = qml.device("default.qubit", wires=2, shots=None)

        # 构建一个2线QNode：随机直积输入 -> 施加给定两比特门序列 -> 返回子系统密度矩阵
        @qml.qnode(self._dev2, interface=None)
        def qnode_two_qubit(ry0, rz0, ry1, rz1, gate_kind, theta):
            # 随机直积输入
            qml.RY(ry0, wires=0); qml.RZ(rz0, wires=0)
            qml.RY(ry1, wires=1); qml.RZ(rz1, wires=1)
            # 施加被测两比特块
            if gate_kind == 0:      # 单层 IsingXX+YY+ZZ 同角度（与你模型的“协同块”一致）
                qml.IsingXX(theta, wires=[0,1])
                qml.IsingYY(theta, wires=[0,1])
                qml.IsingZZ(theta, wires=[0,1])
            elif gate_kind == 1:    # CZ
                qml.CZ(wires=[0,1])
            else:
                pass
            return qml.density_matrix(0)
        self._qnode_two_qubit = qnode_two_qubit

    @staticmethod
    def _linear_entropy(rhoA: np.ndarray) -> float:
        return float(1.0 - np.trace(rhoA @ rhoA).real)

    def _ep_monte_carlo(self, gate_kind:int, theta:float=0.0) -> float:
        # gate_kind: 0=Ising(XX+YY+ZZ 同角), 1=CZ
        rng = np.random.default_rng(self.seed)
        vals = []
        for _ in range(self.n_mc):
            u0, v0, u1, v1 = rng.random(4) * 2*np.pi
            rhoA = self._qnode_two_qubit(u0, v0, u1, v1, gate_kind, theta).numpy()
            vals.append(self._linear_entropy(rhoA))
        return float(np.mean(vals))

    def _ensure_open(self):
        if self._writer is None:
            os.makedirs(os.path.dirname(self.csv_path) or ".", exist_ok=True)
            print("[EP] writing to:", os.path.abspath(self.csv_path))
            self._f = open(self.csv_path, "w", newline="", encoding="utf-8")
            self._writer = pd.DataFrame(columns=self._header)

    def log_step(self, step:int, generator) -> None:
        """
        generator: 你的 PatchQuantumGenerator 实例。
        约定：每个生成器子模块有 .q_params 列表，每个元素是长度18的参数向量。
        我们：
          - L0_U3: 仅局域 -> EP=0
          - L1_Ising: 角度取所有子生成器的 weights[6] 的平均；该层为 XX+YY+ZZ 协同块
          - L2/L4/L5: CZ -> EP=2/9
          - L3_Ising: 角度取 weights[11] 的平均；该层为 XX+YY+ZZ 协同块
        """
        self._ensure_open()

        # 角度聚合（跨 n_generators 求平均，稳健一些）
        with torch.no_grad():
            thetas_6 = []
            thetas_11 = []
            for p in generator.q_params:
                vec = p.detach().cpu().numpy().astype(float)
                if len(vec) >= 12:
                    thetas_6.append(float(vec[6]))
                    thetas_11.append(float(vec[11]))
            theta6 = float(np.mean(thetas_6)) if thetas_6 else 0.0
            theta11 = float(np.mean(thetas_11)) if thetas_11 else 0.0

        # 注意：你的模型里 IsingXX/YY/ZZ 的函数参数就是“phi”，而物理上 exp(-i (phi/2) σα⊗σα)。
        # 但我们在这里只做一致的相对比较：直接用相同的角度给到估计电路（不会影响趋势）。
        EP_L0 = 0.0
        EP_L1 = self._ep_monte_carlo(gate_kind=0, theta=theta6)
        EP_L2 = 2.0/9.0
        EP_L3 = self._ep_monte_carlo(gate_kind=0, theta=theta11)
        EP_L4 = 2.0/9.0
        EP_L5 = 2.0/9.0

        row = {"iter": step, "L0_U3":EP_L0, "L1_Ising(theta=w[6])":EP_L1,
               "L2_CZ":EP_L2, "L3_Ising(theta=w[11])":EP_L3,
               "L4_CZ":EP_L4, "L5_CZ":EP_L5}

        # 累积到 DataFrame（最后统一落盘，避免频繁IO）
        self._writer.loc[len(self._writer)] = row
        if step % 1000 == 0:
            self.flush()

    def flush(self):
        if self._writer is not None:
            self._writer.to_csv(self.csv_path, index=False)

    def close(self):
        self.flush()
        self._writer = None
        if hasattr(self, "_f") and self._f:
            self._f.close()

    @staticmethod
    def plot_heatmap(csv_path:str, out_png:str="ep_layer_heatmap.png"):
        df = pd.read_csv(csv_path).sort_values("iter")
        iters = df["iter"].to_numpy()
        layer_cols = [c for c in df.columns if c != "iter"]
        E = df[layer_cols].to_numpy().T  # [L, T]

        plt.figure(figsize=(8.6, 4.9), dpi=150)
        im = plt.imshow(E, aspect="auto", origin="lower",
                        extent=[iters.min(), iters.max(), 0, E.shape[0]-1],
                        vmin=0.0, vmax=2/9.0)
        plt.xlabel("Iteration"); plt.ylabel("Layer index")
        cbar = plt.colorbar(im, label="EP (avg. linear entropy)")
        plt.title(f"Layer × Iteration EP Heatmap\n{os.path.abspath(csv_path)}")
        plt.yticks(range(len(layer_cols)), layer_cols, fontsize=8)
        plt.tight_layout()
        plt.savefig(out_png, bbox_inches="tight")
        print("[EP] Saved heatmap ->", os.path.abspath(out_png))

        # 一并输出“峰值层/后半程均值最高层”
        peak_col = df[layer_cols].max().idxmax()
        peak_val = df[peak_col].max()
        peak_iter = int(df.loc[df[peak_col].idxmax(), "iter"])
        tail = df[df["iter"] >= df["iter"].quantile(0.5)]
        mean_col = tail[layer_cols].mean().idxmax()
        mean_val = tail[mean_col].mean()
        print(f"[EP] Peak: {peak_col} | EP_max={peak_val:.4f} @ iter={peak_iter}")
        print(f"[EP] Mean(tail): {mean_col} | EP_mean={mean_val:.4f}")

# ========================== 1) 随机种子 ==========================
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# ========================== 2) 下载 optdigits.tra ==========================
data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)

dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra"
local_file = os.path.join(data_dir, "optdigits.tra")

if not os.path.isfile(local_file):
    print("正在下载 optdigits.tra 数据集...")
    urllib.request.urlretrieve(dataset_url, local_file)
    print("下载完成！")

csv_file = local_file

# ========================== 3) 数据集（仅使用标签=0） ==========================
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
        image = self.df.iloc[idx, :-1] / 16.0   # 归一化到[0,1]
        image = np.array(image).astype(np.float32).reshape(8, 8)
        if self.transform:
            image = self.transform(image)       # -> (1,8,8)
        return image, 0

image_size = 8
batch_size = 1

transform = transforms.Compose([transforms.ToTensor()])
dataset = DigitsDataset(csv_file=csv_file, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# 小可视化
plt.figure(figsize=(8, 2))
for i in range(8):
    image = dataset[i][0].reshape(image_size, image_size)
    plt.subplot(1, 8, i + 1)
    plt.axis('off')
    plt.imshow(image.numpy(), cmap='gray')
plt.show()

# ========================== 4) 判别器 ==========================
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

# ========================== 5) 量子电路与生成器 ==========================
n_qubits = 4
q_depth = 6
n_generators = 4

try:
    dev = qml.device("lightning.gpu", wires=n_qubits)
except Exception as e:
    print("Warning: lightning.gpu not available, falling back to default.qubit")
    dev = qml.device("default.qubit", wires=n_qubits)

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
            for y in range(1, n_qubits - 1, 3):
                qml.IsingXX(weights[11], wires=[y, y + 1])
                qml.IsingYY(weights[11], wires=[y, y + 1])
                qml.IsingZZ(weights[11], wires=[y, y + 1])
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
            for y in range(0, n_qubits - 1, 2):
                qml.IsingXX(weights[6], wires=[y, y + 1])
                qml.IsingYY(weights[6], wires=[y, y + 1])
                qml.IsingZZ(weights[6], wires=[y, y + 1])

    return qml.probs(wires=list(range(n_qubits)))

def partial_measure(noise, weights):
    probs = quantum_circuit(noise, weights)  # torch.Tensor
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
        # 每次生成 2^n_qubits = 16 像素的“patch”，拼接成 64 像素
        patch_size = 2 ** n_qubits
        images = torch.tensor([], device=x.device)
        images = images.view(x.size(0), 0)
        for params in self.q_params:
            patches = torch.tensor([], device=x.device).view(0, patch_size)
            for elem in x:
                q_out = partial_measure(elem, params).float().unsqueeze(0)
                patches = torch.cat((patches, q_out))
            images = torch.cat((images, patches), 1)
        return images  # [B,64]

# ========================== 6) KL 和 SSIM（win_size=5） ==========================
def compute_kl_divergence(real, fake, eps=1e-10):
    """real/fake: [batch, 64]"""
    real_prob = torch.softmax(real, dim=1)
    fake_prob = torch.softmax(fake, dim=1)
    kl = torch.sum(real_prob * torch.log((real_prob + eps) / (fake_prob + eps)), dim=1)
    return torch.mean(kl)

def compute_sc_score(real, fake, win_size=5):
    """使用 SSIM（win_size=5），real/fake: [batch, 64]"""
    batch_size = real.shape[0]
    scores = []
    for i in range(batch_size):
        real_img = real[i].detach().cpu().numpy().reshape(image_size, image_size)
        fake_img = fake[i].detach().cpu().numpy().reshape(image_size, image_size)
        try:
            s = ssim(real_img, fake_img, data_range=1.0, win_size=win_size, channel_axis=None)
        except TypeError:
            s = ssim(real_img, fake_img, data_range=1.0, win_size=win_size)
        scores.append(s)
    return float(np.mean(scores))

# ========================== 7) FID 工具（像素回退可能发生） ==========================
class FIDFeatureExtractor:
    """优先使用 Inception-V3(Imagenet 预训练) 提取 2048 维特征；失败则回退为 64 维像素特征。"""
    def __init__(self, device="cpu"):
        self.device = torch.device("cpu")  # 为兼容性与稳定性，统一在 CPU 上计算 FID
        self.use_inception = False
        self.model = None
        self._init_model()

    def _init_model(self):
        try:
            from torchvision.models import inception_v3, Inception_V3_Weights
            weights = Inception_V3_Weights.DEFAULT
            model = inception_v3(weights=weights, aux_logits=False)
            model.fc = nn.Identity()
            model.eval().to(self.device)
            self.model = model
            self.use_inception = True
        except Exception:
            try:
                from torchvision.models import inception_v3
                model = inception_v3(pretrained=True, aux_logits=False)
                model.fc = nn.Identity()
                model.eval().to(self.device)
                self.model = model
                self.use_inception = True
            except Exception:
                self.model = None
                self.use_inception = False
                print("[FID] Inception-V3 不可用，回退为像素特征（数值不可与标准 FID 对比）。")

    @torch.no_grad()
    def features(self, imgs_1x8x8: torch.Tensor) -> np.ndarray:
        imgs = imgs_1x8x8.to(self.device)
        if self.use_inception:
            x = imgs.repeat(1, 3, 1, 1)
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            feats = self.model(x).detach().cpu().numpy()
            return feats
        else:
            return imgs.view(imgs.size(0), -1).detach().cpu().numpy()

def _covariance(feats: np.ndarray):
    mu = np.mean(feats, axis=0)
    X = feats - mu
    sigma = (X.T @ X) / max(len(feats) - 1, 1)
    return mu, sigma

def _sqrtm_spd(A: np.ndarray):
    vals, vecs = np.linalg.eigh(A)
    vals = np.clip(vals, 0.0, None)
    return (vecs * np.sqrt(vals)) @ vecs.T

def _invsqrt_spd(A: np.ndarray):
    vals, vecs = np.linalg.eigh(A)
    vals = np.clip(vals, 1e-12, None)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T

def frechet_distance(mu1, s1, mu2, s2, eps=1e-6):
    D = s1.shape[0]
    s1 = s1 + eps * np.eye(D)
    s2 = s2 + eps * np.eye(D)
    s1_sqrt = _sqrtm_spd(s1)
    s1_inv_sqrt = _invsqrt_spd(s1)
    inner = s1_inv_sqrt @ s2 @ s1_inv_sqrt
    covmean = s1_sqrt @ _sqrtm_spd(inner) @ s1_sqrt
    diff = mu1 - mu2
    fid = float(diff.dot(diff) + np.trace(s1 + s2 - 2.0 * covmean))
    return fid

def compute_fid_from_images(extractor: FIDFeatureExtractor, real_imgs: torch.Tensor, fake_imgs: torch.Tensor):
    real_feats = extractor.features(real_imgs)
    fake_feats = extractor.features(fake_imgs)
    mu1, s1 = _covariance(real_feats)
    mu2, s2 = _covariance(fake_feats)
    return frechet_distance(mu1, s1, mu2, s2)

# ========================== 8) 初始化网络与优化器 ==========================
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

# ---- FID 评估准备 ----
N_eval = min(64, len(dataset))
eval_real_imgs = []
for i in range(N_eval):
    eval_real_imgs.append(dataset[i][0])   # (1,8,8)
eval_real_imgs = torch.stack(eval_real_imgs, dim=0)  # [N_eval,1,8,8]
fid_extractor = FIDFeatureExtractor(device="cpu")

# ---- 新增：EP记录器 ----
os.makedirs("logs/ep", exist_ok=True)
ep_csv = os.path.join("logs/ep", "ep_layer_log.csv")
EP = EPTools(csv_path=ep_csv, n_mc=128, seed=42)
LOG_EVERY = 20   # 每20步记录一次EP（可调：越小越细，越大越快）

# ========================== 9) 训练循环 ==========================
counter = 0
results = []  # 存每 50 轮的 8 张生成图

while True:
    for i, (data, _) in enumerate(dataloader):
        data = data.reshape(-1, image_size * image_size)
        real_data = data.to(device)

        noise = torch.rand(batch_size, n_qubits, device=device) * math.pi / 2
        fake_data = generator(noise)

        # -- 训练判别器
        discriminator.zero_grad()
        outD_real = discriminator(real_data).view(-1)
        outD_fake = discriminator(fake_data.detach()).view(-1)
        errD_real = criterion(outD_real, real_labels)
        errD_fake = criterion(outD_fake, fake_labels)
        errD = (errD_real + errD_fake) / 2
        errD.backward()
        optD.step()

        # -- 训练生成器
        generator.zero_grad()
        outD_fake = discriminator(fake_data).view(-1)
        errG = criterion(outD_fake, real_labels)
        errG.backward()
        optG.step()

        # -- 评估
        with torch.no_grad():
            kl_value = compute_kl_divergence(real_data, fake_data)
            sc_value = compute_sc_score(real_data, fake_data, win_size=5)

            noise_eval = torch.rand(N_eval, n_qubits, device=device) * math.pi / 2
            fake_eval_flat = generator(noise_eval)
            fake_eval_imgs = fake_eval_flat.view(N_eval, 1, 8, 8)
            fid_value = compute_fid_from_images(
                fid_extractor,
                eval_real_imgs,
                fake_eval_imgs.cpu()
            )

        counter += 1

        # ---- 新增：记录EP
        if counter % LOG_EVERY == 0:
            EP.log_step(counter, generator)

        if counter % 10 == 0:
            print(
                f"Iteration: {counter:4d} | D {errD.item():.3f} | G {errG.item():.3f} "
                f"| KL {kl_value:.3f} | SSIM(w5) {sc_value:.3f} | FID {fid_value:.2f}"
            )
            test_images = generator(fixed_noise).view(8, 1, image_size, image_size).cpu().detach()
            if counter % 50 == 0:
                results.append(test_images)

        if counter == num_iter:
            break
    if counter == num_iter:
        break

# ========================== 10) 训练结束后：收尾、画热图 ==========================
EP.close()  # flush CSV

if len(results) == 0:
    print("[Viz] 没有可视化快照。")
else:
    cols = 2
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 8, rows * 4))
    axes = np.atleast_1d(axes).ravel()

    for i, images in enumerate(results):
        grid = make_grid(images, nrow=8, padding=2, normalize=True)
        g = grid.permute(1, 2, 0).cpu().numpy()
        axes[i].imshow(g.squeeze(), cmap="gray")
        axes[i].set_title(f"Iter {50 * (i + 1)}", fontsize=10)
        axes[i].set_xticks([]); axes[i].set_yticks([])

    for j in range(len(results), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    os.makedirs("viz", exist_ok=True)
    out_path = os.path.join("viz", "overview_snapshots.png")
    plt.savefig(out_path, dpi=200)
    plt.show()
    print(f"[Viz] 已保存总览大图到: {out_path}")

# —— 自动画 EP 热图 —— #
EP.plot_heatmap(ep_csv, out_png="ep_layer_heatmap.png")
