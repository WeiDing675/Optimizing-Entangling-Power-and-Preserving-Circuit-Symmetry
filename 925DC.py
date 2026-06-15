# ============================================================
#  Fashion-MNIST (T-shirt) | WGAN-GP + Quantum Generators (4q)
#  Plain vs Mirror-Symmetric  —— 稳定对比 & 清晰出图（整合完整版）
#  关键：28×28、上采样+卷积、EMA 采样、谱归一化 Critic、特征匹配、twirl→0
# ============================================================
import os, random, math, csv, copy, collections
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms, utils as vutils
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import pennylane as qml
from skimage.metrics import structural_similarity as ssim

# ---------------- Switches ----------------
USE_FD = True
SAVE_ROOT    = "viz"
METRICS_DIR  = Path(SAVE_ROOT) / "metrics"
os.makedirs(SAVE_ROOT, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- Hyperparams ----------------
SEED         = 42
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float32)

IMG_SIZE     = 28          # ↑ 从16提升到28（原生分辨率）
BATCH_SIZE   = 64
Z_DIM        = 16
Q_WIRES      = 4
Q_LAYERS     = 4

EPOCHS       = 40
LR_G_FRONT, LR_D_FRONT = 1e-4, 2e-4
LR_G_BACK,  LR_D_BACK  = 2e-4, 1e-4
SWITCH_EPOCH = 15

N_CRITIC     = 5           # 28×28后，5次已足够
GP_LAMBDA    = 10.0
SAMPLE_COUNT = 1000

BACKEND      = "default.qubit"

random.seed(SEED); torch.manual_seed(SEED); np.random.seed(SEED)

# ---------------- Data ----------------
tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),   # 只在 real 上
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5])
])
root = "./data"
train_full = datasets.FashionMNIST(root, train=True, download=True, transform=tfm)
idx_tshirt = [i for i,(_,y) in enumerate(train_full) if y==0]
train      = Subset(train_full, idx_tshirt[:SAMPLE_COUNT])
loader     = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

def flip_lr(x): return torch.flip(x, dims=[3])

def sched_alpha_twirl(ep, total=EPOCHS, start=0.70, end=0.00):   # 退火至0，后期更锐利
    t = (ep-1)/(total-1+1e-9); return start + (end-start)*t

# ================= Metrics =================
@torch.no_grad()
def symmetry_score(x):
    num = (x - torch.flip(x, dims=[3])).abs().sum(dim=[1,2,3])
    den = x.abs().sum(dim=[1,2,3]) + 1e-6
    return (num/den).mean().item()     # ↓ 越低越好

@torch.no_grad()
def diversity_batch_std(x):
    return x.flatten(1).std(dim=1).mean().item()  # ↑ 越高越好

@torch.no_grad()
def diversity_pairwise_l2(x, n_pairs=768):
    B = x.size(0)
    if B < 2: return 0.0
    x01 = (x.clamp(-1,1) + 1)/2.0
    idx1 = torch.randint(0, B, (n_pairs,), device=x.device)
    idx2 = torch.randint(0, B, (n_pairs,), device=x.device)
    d = (x01[idx1] - x01[idx2]).pow(2).mean(dim=[1,2,3]).sqrt()
    return d.mean().item()             # ↑ 越高越好

@torch.no_grad()
def ssim_to_flip(x):
    x01 = (x.clamp(-1,1) + 1)/2.0
    vals=[]
    for i in range(x01.size(0)):
        a = x01[i,0].detach().cpu().numpy()
        b = torch.flip(x01[i,0], dims=[1]).detach().cpu().numpy()
        vals.append(ssim(a, b, data_range=1.0))
    return float(sum(vals)/len(vals)) if vals else 0.0  # ↑ 越高越好

@torch.no_grad()
def edge_symmetry(x):
    # Sobel 边缘对称性（↓ 越低越好）
    kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=x.dtype, device=x.device).view(1,1,3,3)
    ky = kx.transpose(2,3)
    x01 = (x.clamp(-1,1) + 1)/2.0
    gx = F.conv2d(x01, kx, padding=1); gy = F.conv2d(x01, ky, padding=1)
    e  = torch.sqrt(gx*gx + gy*gy)
    num = (e - flip_lr(e)).abs().sum(dim=[1,2,3])
    den = e.abs().sum(dim=[1,2,3]) + 1e-6
    return (num/den).mean().item()

# ---- FD@Critic 去噪缓存 ----
def critic_features(critic, x):
    was_training = critic.training
    critic.eval()
    with torch.no_grad():
        feats = critic.body(x)
        if feats.ndim > 2: feats = feats.view(feats.size(0), -1)
    if was_training: critic.train()
    return feats

def _cov(t):
    mu = t.mean(dim=0, keepdim=True)
    xc = t - mu
    return (xc.T @ xc) / max(1, (t.size(0)-1)), mu.squeeze(0)

@torch.no_grad()
def frechet_distance(mu1, cov1, mu2, cov2, eps=1e-6):
    diff = (mu1 - mu2); diff_term = diff.dot(diff).item()
    cov1 = cov1 + eps*torch.eye(cov1.size(0), device=cov1.device)
    cov2 = cov2 + eps*torch.eye(cov2.size(0), device=cov2.device)
    U1,S1,V1 = torch.linalg.svd(cov1, full_matrices=False)
    C1h = (U1 * S1.clamp_min(0).sqrt()) @ V1
    A = C1h @ cov2 @ C1h.T
    UA,SA,VA = torch.linalg.svd(A, full_matrices=False)
    sqrtA = (UA * SA.clamp_min(0).sqrt()) @ VA
    trace_term = torch.trace(cov1 + cov2 - 2.0*sqrtA).item()
    return diff_term + trace_term

class FeatCache:
    def __init__(self, max_items=6):
        self.real = collections.deque(maxlen=max_items)
        self.fake = collections.deque(maxlen=max_items)
    def push(self, real_feat, fake_feat):
        self.real.append(real_feat.detach()); self.fake.append(fake_feat.detach())
    def stats(self):
        if not self.real or not self.fake: return None
        fr = torch.cat(list(self.real), dim=0)
        ff = torch.cat(list(self.fake), dim=0)
        cov_r, mu_r = _cov(fr); cov_f, mu_f = _cov(ff)
        return frechet_distance(mu_r, cov_r, mu_f, cov_f)
FD_CACHE = FeatCache(max_items=6)

@torch.no_grad()
def eval_quick_curves(tag, G, D, step, real_batch=None, device=DEVICE, fd_batch=1024):
    z = torch.randn(fd_batch, Z_DIM, device=device)
    x = G(z)
    sym  = symmetry_score(x)
    dstd = diversity_batch_std(x)
    dpair= diversity_pairwise_l2(x, n_pairs=768)
    ss   = ssim_to_flip(x)
    es   = edge_symmetry(x)
    row = {"tag": tag, "step": int(step),
           "sym": sym, "div_std": dstd, "div_pair": dpair,
           "ssim_flip": ss, "edge_sym": es}
    if USE_FD and real_batch is not None:
        rb = real_batch.to(device)[:min(fd_batch, real_batch.size(0))]
        fr = critic_features(D, rb)
        ff = critic_features(D, x[:rb.size(0)])
        FD_CACHE.push(fr, ff)
        fd = FD_CACHE.stats()
        if fd is not None: row["fd_critic"] = float(fd)
    return row

def append_and_plot(tag, log, out_csv, out_png):
    import pandas as pd
    write_header = not out_csv.exists()
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log.keys()))
        if write_header: w.writeheader()
        w.writerow(log)
    df = pd.read_csv(out_csv)
    plt.figure(figsize=(8.6,4.6))
    plt.plot(df["step"], df["sym"],       label="Symmetry ↓")
    plt.plot(df["step"], df["div_std"],   label="Diversity-Std ↑")
    plt.plot(df["step"], df["div_pair"],  label="Diversity-Pair ↑")
    plt.plot(df["step"], df["ssim_flip"], label="SSIM-to-Flip ↑")
    plt.plot(df["step"], df["edge_sym"],  label="Edge-Sym ↓")
    if USE_FD and "fd_critic" in df.columns:
        plt.plot(df["step"], df["fd_critic"], label="FD@Critic ↓", alpha=0.75)
    plt.xlabel("Step"); plt.ylabel("Score")
    plt.title(f"Training Curves - {tag}")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_png, dpi=170); plt.close()

# ---------------- Critic（谱归一化 + 安全版 MinibatchStd） ----------------
class MinibatchStdDev(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__(); self.eps = eps
    def forward(self, x):
        B,C,H,W = x.shape
        if B <= 1:
            return torch.cat([x, torch.zeros(B,1,H,W, device=x.device, dtype=x.dtype)], dim=1)
        y = x - x.mean(dim=0, keepdim=True)
        y = torch.sqrt(y.pow(2).mean(dim=0) + self.eps)  # [C,H,W]
        y = y.mean().view(1,1,1,1).repeat(B,1,H,W)       # 标量通道
        return torch.cat([x, y], dim=1)

def sn(layer):  # spectral norm
    return nn.utils.spectral_norm(layer)

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            sn(nn.Conv2d(1,  96, 4, 2, 1)), nn.LeakyReLU(0.2, True),    # 28->14
            sn(nn.Conv2d(96, 192,4, 2, 1)), nn.LeakyReLU(0.2, True),    # 14->7
            MinibatchStdDev(),
            sn(nn.Conv2d(193,192,3,1,1)), nn.LeakyReLU(0.2, True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            sn(nn.Linear(192*(IMG_SIZE//4)*(IMG_SIZE//4), 1))           # 7×7
        )
        self.apply(self._init_weights)
    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
    def forward(self, x):
        return self.head(self.body(x))

# ---------------- EMA for G（采样更清晰） ----------------
# ---- 替换原来的 EMA 类 ----
class EMA:
    def __init__(self, model, beta=0.999, device=None):
        self.beta = beta
        self.shadow = {}
        # 初始化 shadow，逐项拷贝，保持 dtype/device
        for k, v in model.state_dict().items():
            self.shadow[k] = v.detach().clone()

    @staticmethod
    def _is_fp(t: torch.Tensor) -> bool:
        return torch.is_floating_point(t)

    def update(self, model):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v_detached = v.detach()
                # 若 shadow 里还没有该键（极少见的动态注册），补上
                if k not in self.shadow:
                    self.shadow[k] = v_detached.clone()
                    continue

                # 设备不同时报到同一设备
                if self.shadow[k].device != v_detached.device:
                    self.shadow[k] = self.shadow[k].to(v_detached.device)

                if self._is_fp(v_detached):
                    # 仅对浮点做 EMA
                    self.shadow[k].mul_(self.beta).add_(v_detached, alpha=1 - self.beta)
                else:
                    # 非浮点（如 num_batches_tracked: long）直接覆盖
                    self.shadow[k] = v_detached.clone()

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)

# ---------------- Quantum parts ----------------
def mirror_layer(theta_rot, theta_xx, theta_zz):
    # 单比特旋转（对称共享）
    qml.RY(theta_rot[0],0); qml.RY(theta_rot[0],1)
    qml.RZ(theta_rot[1],0); qml.RZ(theta_rot[1],1)
    qml.RX(theta_rot[2],0); qml.RX(theta_rot[2],1)
    qml.RY(theta_rot[3],2); qml.RY(theta_rot[3],3)
    qml.RZ(theta_rot[4],2); qml.RZ(theta_rot[4],3)
    qml.RX(theta_rot[5],2); qml.RX(theta_rot[5],3)
    # 成对/跨端对称耦合
    qml.IsingXX(theta_xx[0],[0,1]); qml.IsingXX(theta_xx[0],[2,3])
    qml.IsingXX(theta_xx[1],[0,2]); qml.IsingXX(theta_xx[1],[1,3])
    qml.IsingXX(theta_xx[2],[0,3]); qml.IsingXX(theta_xx[2],[1,2])
    qml.IsingZZ(theta_zz[0],[0,1]); qml.IsingZZ(theta_zz[0],[2,3])
    qml.IsingZZ(theta_zz[1],[0,2]); qml.IsingZZ(theta_zz[1],[1,3])
    qml.IsingZZ(theta_zz[2],[0,3]); qml.IsingZZ(theta_zz[2],[1,2])

def plain_layer(rot_vec, xx_vec, zz_vec):
    for w in range(4):
        rx, ry, rz = rot_vec[3*w:3*w+3]
        qml.RX(rx,w); qml.RY(ry,w); qml.RZ(rz,w)
    edges=[(0,1),(1,2),(2,3)]
    for k,e in enumerate(edges): qml.IsingXX(xx_vec[k], e)
    for k,e in enumerate(edges): qml.IsingZZ(zz_vec[k], e)

dev_plain  = qml.device(BACKEND, wires=Q_WIRES)
dev_mirror = qml.device(BACKEND, wires=Q_WIRES)

@qml.qnode(dev_plain, interface="torch", diff_method="backprop")
def qblock_plain(zpair, thetas):
    for t in thetas:
        qml.RY(zpair[0],0); qml.RY(zpair[0],1)
        qml.RY(zpair[1],2); qml.RY(zpair[1],3)
        plain_layer(t[0], t[1], t[2])
    obs=[]
    for w in range(4): obs.append(qml.expval(qml.PauliZ(w)))
    for w in range(4): obs.append(qml.expval(qml.PauliX(w)))
    for ij in [(0,1),(1,2),(2,3),(0,3)]: obs.append(qml.expval(qml.PauliZ(ij[0])@qml.PauliZ(ij[1])))
    return obs

@qml.qnode(dev_mirror, interface="torch", diff_method="backprop")
def qblock_mirror(zpair, thetas):
    for t in thetas:
        qml.RY(zpair[0],0); qml.RY(zpair[0],1)
        qml.RY(zpair[1],2); qml.RY(zpair[1],3)
        mirror_layer(t[0], t[1], t[2])
    obs=[]
    for w in range(4): obs.append(qml.expval(qml.PauliZ(w)))
    for w in range(4): obs.append(qml.expval(qml.PauliX(w)))
    for ij in [(0,1),(2,3),(0,2),(1,3)]: obs.append(qml.expval(qml.PauliZ(ij[0])@qml.PauliZ(ij[1])))
    return obs

def _stack_qnode_output_to_torch(out, device):
    if isinstance(out, (list, tuple)):
        elems=[]
        for o in out:
            if not isinstance(o, torch.Tensor):
                o = torch.as_tensor(o, dtype=torch.float32, device=device)
            else:
                o = o.to(device=device, dtype=torch.float32)
            elems.append(o.view(()))
        return torch.stack(elems).view(-1)
    elif isinstance(out, torch.Tensor):
        return out.to(device=device, dtype=torch.float32).view(-1)
    else:
        return torch.as_tensor(out, dtype=torch.float32, device=device).view(-1)

# ---------------- Generators (上采样+卷积 + 末层额外Conv32) ----------------
def init_small_(p):
    if isinstance(p, nn.Parameter): nn.init.normal_(p, mean=0.0, std=0.02)

class BaseQGen(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_zpair = nn.Sequential(
            nn.Linear(Z_DIM, 64), nn.LeakyReLU(0.2, True),
            nn.Linear(64, 2)
        )
        # 起步 64×7×7，对应 28×28
        self.fc_proj = nn.Sequential(nn.Linear(12, 64*7*7), nn.LeakyReLU(0.2, True))
        self.deconv  = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),     # 7->14
            nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2, True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),     # 14->28
            nn.Conv2d(64, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, True),

            nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, True),  # ← 新增重整化层
            nn.Conv2d(32, 1,  3, 1, 1), nn.Tanh()
        )
        self.apply(self._init_weights)
    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

class PlainQGen(BaseQGen):
    def __init__(self, q_layers=Q_LAYERS):
        super().__init__()
        self.q_thetas = nn.ParameterList()
        for _ in range(q_layers):
            p = nn.Parameter(torch.zeros(18)); init_small_(p); self.q_thetas.append(p)
    def forward(self, z):
        B=z.size(0); zpair=self.fc_zpair(z)
        thetas=[]
        for p in self.q_thetas:
            rot=p[0:12]; xx=p[12:15]; zz=p[15:18]
            thetas.append((rot,xx,zz))
        feats=[]
        for b in range(B):
            out = qblock_plain(zpair[b], thetas)
            feats.append(_stack_qnode_output_to_torch(out, z.device))
        qfeat = torch.stack(feats,0)
        h = self.fc_proj(qfeat).view(B,64,7,7)
        return self.deconv(h)

class SymQGen(BaseQGen):
    def __init__(self, q_layers=Q_LAYERS, alpha_twirl=0.70):
        super().__init__()
        self.alpha_twirl = alpha_twirl
        self.q_thetas = nn.ParameterList()
        for _ in range(q_layers):
            p = nn.Parameter(torch.zeros(12)); init_small_(p); self.q_thetas.append(p)  # rot6+xx3+zz3
    def forward(self, z):
        B=z.size(0); zpair=self.fc_zpair(z)
        thetas=[]
        for p in self.q_thetas:
            rot=p[0:6]; xx=p[6:9]; zz=p[9:12]
            thetas.append((rot,xx,zz))
        feats=[]
        for b in range(B):
            out = qblock_mirror(zpair[b], thetas)
            feats.append(_stack_qnode_output_to_torch(out, z.device))
        qfeat = torch.stack(feats,0)
        h = self.fc_proj(qfeat).view(B,64,7,7)
        img = self.deconv(h)
        if self.alpha_twirl>0:
            img = (1-self.alpha_twirl)*img + self.alpha_twirl*flip_lr(img)
        return img

# ---------------- WGAN-GP utils ----------------
def gradient_penalty(critic, real, fake):
    B = real.size(0)
    eps = torch.rand(B,1,1,1, device=real.device)
    x_hat = eps*real + (1-eps)*fake
    x_hat.requires_grad_(True)
    d_hat = critic(x_hat)
    grads = torch.autograd.grad(
        outputs=d_hat, inputs=x_hat,
        grad_outputs=torch.ones_like(d_hat),
        create_graph=True, only_inputs=True
    )[0]
    grads = grads.view(B,-1)
    return ((grads.norm(2, dim=1)-1.0)**2).mean()

# ---------------- Train with online metrics ----------------
def train_wgangp(tag, G, D, is_sym=False, save_every=50, metric_every=10):
    G = G.to(DEVICE); D = D.to(DEVICE)

    # TTUR + 轻微 weight decay 约束 Plain（防止靠自由度拼对称）
    wdG = 0.0 if is_sym else 1e-4
    wdD = 0.0
    optG = optim.Adam(G.parameters(), lr=LR_G_FRONT, betas=(0.0, 0.9), weight_decay=wdG)
    optD = optim.Adam(D.parameters(), lr=LR_D_FRONT, betas=(0.0, 0.9), weight_decay=wdD)

    ema = EMA(G, beta=0.999)

    fixed_z = torch.randn(64, Z_DIM, device=DEVICE)
    csv_path = METRICS_DIR / f"{tag}_metrics.csv"
    png_path = METRICS_DIR / f"{tag}_metrics.png"
    step = 0

    for ep in range(1, EPOCHS+1):
        if is_sym and isinstance(G, SymQGen):
            G.alpha_twirl = sched_alpha_twirl(ep)

        if ep == SWITCH_EPOCH+1:
            for pg in optG.param_groups: pg['lr'] = LR_G_BACK
            for pg in optD.param_groups: pg['lr'] = LR_D_BACK

        for xr, _ in loader:
            xr = xr.to(DEVICE)

            # --- n_critic ---
            for _ in range(N_CRITIC):
                z  = torch.randn(BATCH_SIZE, Z_DIM, device=DEVICE)
                xf = G(z).detach()
                d_real = D(xr); d_fake = D(xf)
                gp = gradient_penalty(D, xr, xf)
                lossD = -(d_real.mean() - d_fake.mean()) + GP_LAMBDA*gp
                optD.zero_grad(set_to_none=True); lossD.backward(); optD.step()

            # --- G step ---
            z  = torch.randn(BATCH_SIZE, Z_DIM, device=DEVICE)
            xf = G(z); d_fake = D(xf)

            # 轻量特征匹配（两路都用，保持公平）
            with torch.no_grad():
                xr_small, _ = next(iter(loader))
                xr_small = xr_small.to(DEVICE)[:xf.size(0)]
            feat_r = D.body(xr_small).detach()
            feat_f = D.body(xf)
            fm_loss = F.l1_loss(feat_f, feat_r)

            if is_sym:
                # 镜像一致性 + twin 潜码绑定
                z_twin = torch.cat([z[:, Z_DIM//2:], z[:, :Z_DIM//2]], dim=1)
                x_twin = G(z_twin).detach()
                mirror_consistency = (xf - flip_lr(x_twin)).abs().mean()
                sym_reg = (xf - flip_lr(xf)).abs().mean()
                lam_s  = 0.05 + 0.15 * (ep-1)/(EPOCHS-1)
                lam_mc = 0.00 + 0.20 * (ep-1)/(EPOCHS-1)
                reg_term = lam_s*sym_reg + lam_mc*mirror_consistency
            else:
                reg_term = 0.0

            lossG = - d_fake.mean() + 0.1*fm_loss + reg_term
            optG.zero_grad(set_to_none=True); lossG.backward(); optG.step()
            ema.update(G)
            step += 1

            # ---- Online metrics ----
            if step % metric_every == 0:
                real_small, _ = next(iter(loader))
                row = eval_quick_curves(tag, G, D, step, real_small, device=DEVICE, fd_batch=1024)
                append_and_plot(tag, row, csv_path, png_path)
                msg = (f"[METRIC {tag}] step={step} "
                       f"Sym={row['sym']:.3f} Div(std)={row['div_std']:.3f} "
                       f"Div(pair)={row['div_pair']:.3f} SSIMflip={row['ssim_flip']:.3f} EdgeSym={row['edge_sym']:.3f}")
                if USE_FD and 'fd_critic' in row: msg += f" FD@Critic={row['fd_critic']:.2f}"
                print(msg)

            # ---- Save grid (EMA) ----
            if step % save_every == 0:
                with torch.no_grad():
                    G_ema = copy.deepcopy(G).to(DEVICE)
                    ema.copy_to(G_ema)
                    grid = (G_ema(fixed_z).cpu().clamp(-1,1)+1)/2.0
                    vpath = os.path.join(SAVE_ROOT, f"{tag}_step{step}.png")
                    vutils.save_image(grid, vpath, nrow=8, padding=2)
                    print(f"[{tag}] saved {vpath}")

        # 每个 epoch 存一次（EMA）
        with torch.no_grad():
            G_ema = copy.deepcopy(G).to(DEVICE)
            ema.copy_to(G_ema)
            grid = (G_ema(fixed_z).cpu().clamp(-1,1)+1)/2.0
            vpath = os.path.join(SAVE_ROOT, f"{tag}_ep{ep}.png")
            vutils.save_image(grid, vpath, nrow=8, padding=2)
            print(f"[{tag}] saved {vpath}")

# ---------------- Run ----------------
if __name__ == "__main__":
    D1, G1 = Critic(), PlainQGen()
    train_wgangp("plain_wgp", G1, D1, is_sym=False, metric_every=10, save_every=50)

    D2, G2 = Critic(), SymQGen(alpha_twirl=0.70)
    train_wgangp("sym_wgp",   G2, D2, is_sym=True,  metric_every=10, save_every=50)

    print(f"曲线与数据已保存到: {METRICS_DIR}")
