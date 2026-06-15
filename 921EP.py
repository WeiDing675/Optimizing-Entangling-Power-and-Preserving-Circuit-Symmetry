# plot_training_curves_from_csv.py
# 读取 ablation_out_v2/results_ep_<MODE>.csv 并绘制训练曲线
# 依赖：pandas, numpy, matplotlib
import os, math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------- 配置：把 MODE 改成你跑的那个；或直接填完整 CSV 路径 ----------
MODE = "gradient_ascent"   # 或 "curriculum_to_peak" / "small_angle_random"
CSV_PATH = os.path.join("ablation_out_v2", f"results_ep_{MODE}.csv")
OUT_DIR  = "ablation_out_v2"
os.makedirs(OUT_DIR, exist_ok=True)

# --------- 读数据 ----------
df = pd.read_csv(CSV_PATH)
# 兼容 v1：如果没有 mode 列，补上
if "mode" not in df.columns:
    df["mode"] = MODE

# --------- 聚合：按 (group, step) 求均值/方差/seed 数 ----------
g = df.groupby(["group","step"])
agg = g.agg(mu=("ep_sampling","mean"),
            sd=("ep_sampling","std"),
            n=("seed","nunique")).reset_index()
# 单 seed 时 sd 可能为 NaN，置 0
agg["sd"] = agg["sd"].fillna(0.0)
agg["ci"] = 1.96 * agg["sd"] / np.sqrt(np.clip(agg["n"], 1, None))

groups = agg["group"].unique().tolist()
steps  = sorted(agg["step"].unique().tolist())

# --------- 计算“达标时间”(均值首次 >= 0.10) 供标注 ----------
time_to = {}
for gname in groups:
    mu_g = agg[agg["group"]==gname].sort_values("step")["mu"].to_numpy()
    idx  = np.where(mu_g >= 0.10)[0]
    time_to[gname] = int(idx[0]) if idx.size>0 else None

# --------- 图1：单图多曲线（均值 + 95% CI） ----------
plt.figure(figsize=(11, 6.2))
for gname in groups:
    sub = agg[agg["group"]==gname].sort_values("step")
    x, y, ci = sub["step"].to_numpy(), sub["mu"].to_numpy(), sub["ci"].to_numpy()
    plt.plot(x, y, linewidth=1.8, label=gname)
    plt.fill_between(x, y-ci, y+ci, alpha=0.12)
    # 可选：标出达标时间
    tt = time_to[gname]
    if tt is not None:
        ytt = y[tt]
        plt.scatter([tt],[ytt], s=18)
        plt.text(tt+1, ytt, f"{tt}", fontsize=8, va="center")

plt.axhline(0.10, linestyle="--", linewidth=1, alpha=0.5)  # 参考阈值
plt.xlabel("Step")
plt.ylabel("Entangling power (sampling mean ±95% CI)")
plt.title(f"Ablation training curves — mode={MODE}")
plt.grid(True, alpha=0.25)
plt.legend(ncol=3, fontsize=8)
plt.tight_layout()
fig1 = os.path.join(OUT_DIR, f"figure_training_curves_{MODE}.png")
plt.savefig(fig1, dpi=200)
print("[OK] 保存：", fig1)

# --------- 图2：小倍图（每组一个窗，统一坐标） ----------
n = len(groups)
cols = 3
rows = int(np.ceil(n/cols))
fig, axes = plt.subplots(rows, cols, figsize=(12, 3.6*rows), sharex=True, sharey=True)
axes = axes.ravel()

# 统一 y 轴范围（你的峰值约 0.22）
ymin, ymax = 0.0, 0.24

for i, gname in enumerate(groups):
    ax = axes[i]
    sub = agg[agg["group"]==gname].sort_values("step")
    x, y, ci = sub["step"].to_numpy(), sub["mu"].to_numpy(), sub["ci"].to_numpy()
    ax.plot(x, y, linewidth=1.8)
    ax.fill_between(x, y-ci, y+ci, alpha=0.12)
    ax.axhline(0.10, linestyle="--", linewidth=1, alpha=0.5)
    if time_to[gname] is not None:
        ax.axvline(time_to[gname], linestyle=":", linewidth=1, alpha=0.6)
        ax.text(time_to[gname]+1, 0.102, f"{time_to[gname]}", fontsize=8, va="bottom")
    ax.set_title(gname)
    ax.grid(True, alpha=0.25)
    ax.set_ylim(ymin, ymax)

# 补齐空子图
for j in range(i+1, rows*cols):
    fig.delaxes(axes[j])

fig.supylabel("Entangling power")
fig.supxlabel("Step")
fig.suptitle(f"Ablation training curves (small multiples) — mode={MODE}", y=0.98)
plt.tight_layout(rect=[0,0,1,0.96])
fig2 = os.path.join(OUT_DIR, f"figure_training_panels_{MODE}.png")
plt.savefig(fig2, dpi=200)
print("[OK] 保存：", fig2)

# --------- 可选：某一组的“按 seed 的细曲线” ----------
FOCUS = "XX+YY+ZZ"  # 改成你想看的组名；设为 None 可跳过
if FOCUS in groups:
    plt.figure(figsize=(9,4))
    # 先画每个 seed 的细线
    sub_seed = df[df["group"]==FOCUS]
    for sd, sdf in sub_seed.groupby("seed"):
        sdf = sdf.sort_values("step")
        plt.plot(sdf["step"], sdf["ep_sampling"], alpha=0.35, linewidth=1)
    # 再叠加均值+CI
    sub = agg[agg["group"]==FOCUS].sort_values("step")
    plt.plot(sub["step"], sub["mu"], linewidth=2.2)
    plt.fill_between(sub["step"], sub["mu"]-sub["ci"], sub["mu"]+sub["ci"], alpha=0.15)
    plt.axhline(0.10, linestyle="--", linewidth=1, alpha=0.5)
    if time_to[FOCUS] is not None:
        plt.axvline(time_to[FOCUS], linestyle=":", linewidth=1, alpha=0.6)
        plt.text(time_to[FOCUS]+1, 0.102, f"{time_to[FOCUS]}", fontsize=8, va="bottom")
    plt.ylim(ymin, ymax)
    plt.xlabel("Step"); plt.ylabel("Entangling power")
    plt.title(f"{FOCUS} — per-seed curves + mean ±95% CI (mode={MODE})")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    fig3 = os.path.join(OUT_DIR, f"figure_training_{FOCUS.replace('+','_')}_{MODE}.png")
    plt.savefig(fig3, dpi=200)
    print("[OK] 保存：", fig3)
