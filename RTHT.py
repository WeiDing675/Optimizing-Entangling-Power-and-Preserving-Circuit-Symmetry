import numpy as np
import matplotlib.pyplot as plt

def make_blocky_heatmap(
    iters=400,
    layers=6,
    sub_per_layer=40,
    W_low=90,
    levels=18,
    noise_std=0.06,
    seed=7,
    top_yellow=False,                 # 需要顶部 1/6 纯黄就设 True
    cbar_max=0.22,                    # 右侧色条最大值
    savepath="heatmap_blocky_gradient.png"
):
    rng = np.random.default_rng(seed)

    # --- 低分辨率对角趋势（左下->右上递增） ---
    H = layers * sub_per_layer
    x = np.linspace(0, 1, W_low)[None, :]
    y = np.linspace(0, 1, H)[:, None]
    Z_low = (x + (1.0 - y)) / 2.0

    # --- 低频块状噪声 + 分级量化（增强“色素块”质感） ---
    rep_h, rep_w = 10, 6
    noise_coarse = rng.normal(0, noise_std,
                              size=(int(np.ceil(H/rep_h)), int(np.ceil(W_low/rep_w))))
    noise = np.kron(noise_coarse, np.ones((rep_h, rep_w)))[:H, :W_low]
    Z_low = np.clip(Z_low + noise, 0.0, 1.0)
    Z_low = np.floor(Z_low * levels) / (levels - 1)

    # --- 横向最近邻上采样到目标宽度 ---
    scale_x = int(np.ceil(iters / W_low))
    Z = np.repeat(Z_low, scale_x, axis=1)[:, :iters]

    # --- 映射到实际 EP 范围 [0, cbar_max] ---
    Z_plot = Z * cbar_max
    if top_yellow:
        band = H // 6
        Z_plot[:band, :] = cbar_max

    # --- 绘图 ---
    fig, ax = plt.subplots(figsize=(8, 2.6), dpi=200)
    im = ax.imshow(
        Z_plot, origin="upper", interpolation="nearest", aspect="auto",
        vmin=0.0, vmax=cbar_max, cmap="viridis"
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("EP (avg. linear entropy)")
    cbar.set_ticks([0.00, 0.05, 0.10, 0.15, 0.20, cbar_max])  # 以 0.22 尾对齐

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Layer")

    # —— 左侧层号“倒过来”：顶端 6，底部 1
    yticks = [(i + 0.5) * sub_per_layer for i in range(layers)]
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(layers - i) for i in range(layers)])

    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="white", alpha=0.30, linestyle="--", linewidth=0.7)

    fig.tight_layout()
    fig.savefig(savepath, bbox_inches="tight", dpi=200)
    print(f"saved -> {savepath}")

if __name__ == "__main__":
    make_blocky_heatmap()
