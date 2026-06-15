import matplotlib.pyplot as plt
import pandas as pd
import re

# 原始数据（只展示片段，使用你完整的 data 内容）
data = """Iteration: 10, D Loss: 0.688, G Loss: 0.579, KL: 0.356, SC: -0.208
Iteration: 20, D Loss: 0.685, G Loss: 0.589, KL: 0.331, SC: -0.153
Iteration: 30, D Loss: 0.684, G Loss: 0.590, KL: 0.370, SC: -0.175
Iteration: 40, D Loss: 0.680, G Loss: 0.601, KL: 0.339, SC: -0.191
Iteration: 50, D Loss: 0.657, G Loss: 0.612, KL: 0.330, SC: -0.123
Iteration: 60, D Loss: 0.663, G Loss: 0.619, KL: 0.321, SC: -0.161
Iteration: 70, D Loss: 0.669, G Loss: 0.603, KL: 0.302, SC: 0.044
Iteration: 80, D Loss: 0.648, G Loss: 0.629, KL: 0.302, SC: -0.054
Iteration: 90, D Loss: 0.640, G Loss: 0.643, KL: 0.304, SC: -0.036
Iteration: 100, D Loss: 0.646, G Loss: 0.630, KL: 0.294, SC: 0.059
Iteration: 110, D Loss: 0.619, G Loss: 0.658, KL: 0.211, SC: 0.015
Iteration: 120, D Loss: 0.636, G Loss: 0.635, KL: 0.204, SC: 0.161
Iteration: 130, D Loss: 0.634, G Loss: 0.655, KL: 0.202, SC: 0.092
Iteration: 140, D Loss: 0.653, G Loss: 0.606, KL: 0.191, SC: 0.193
Iteration: 150, D Loss: 0.639, G Loss: 0.604, KL: 0.181, SC: 0.190
Iteration: 160, D Loss: 0.629, G Loss: 0.635, KL: 0.177, SC: 0.311
Iteration: 170, D Loss: 0.660, G Loss: 0.594, KL: 0.176, SC: 0.273
Iteration: 180, D Loss: 0.661, G Loss: 0.588, KL: 0.182, SC: 0.381
Iteration: 190, D Loss: 0.665, G Loss: 0.597, KL: 0.168, SC: 0.416
Iteration: 200, D Loss: 0.676, G Loss: 0.600, KL: 0.152, SC: 0.449
Iteration: 210, D Loss: 0.655, G Loss: 0.624, KL: 0.182, SC: 0.309
Iteration: 220, D Loss: 0.714, G Loss: 0.572, KL: 0.163, SC: 0.455
Iteration: 230, D Loss: 0.667, G Loss: 0.600, KL: 0.163, SC: 0.438
Iteration: 240, D Loss: 0.715, G Loss: 0.591, KL: 0.157, SC: 0.482
Iteration: 250, D Loss: 0.677, G Loss: 0.597, KL: 0.153, SC: 0.559
Iteration: 260, D Loss: 0.594, G Loss: 0.726, KL: 0.153, SC: 0.508
Iteration: 270, D Loss: 0.643, G Loss: 0.646, KL: 0.152, SC: 0.419
Iteration: 280, D Loss: 0.655, G Loss: 0.615, KL: 0.153, SC: 0.612
Iteration: 290, D Loss: 0.664, G Loss: 0.657, KL: 0.156, SC: 0.496
Iteration: 300, D Loss: 0.640, G Loss: 0.650, KL: 0.148, SC: 0.497
Iteration: 310, D Loss: 0.612, G Loss: 0.722, KL: 0.140, SC: 0.405
Iteration: 320, D Loss: 0.643, G Loss: 0.680, KL: 0.137, SC: 0.511
Iteration: 330, D Loss: 0.622, G Loss: 0.698, KL: 0.132, SC: 0.483
Iteration: 340, D Loss: 0.597, G Loss: 0.713, KL: 0.115, SC: 0.485
Iteration: 350, D Loss: 0.664, G Loss: 0.635, KL: 0.094, SC: 0.563
Iteration: 360, D Loss: 0.636, G Loss: 0.710, KL: 0.090, SC: 0.587
Iteration: 370, D Loss: 0.646, G Loss: 0.660, KL: 0.088, SC: 0.617
Iteration: 380, D Loss: 0.614, G Loss: 0.744, KL: 0.082, SC: 0.658
Iteration: 390, D Loss: 0.651, G Loss: 0.717, KL: 0.052, SC: 0.552
Iteration: 400, D Loss: 0.596, G Loss: 0.711, KL: 0.061, SC: 0.574
Iteration: 410, D Loss: 0.607, G Loss: 0.728, KL: 0.052, SC: 0.597
Iteration: 420, D Loss: 0.615, G Loss: 0.680, KL: 0.056, SC: 0.575
Iteration: 430, D Loss: 0.605, G Loss: 0.705, KL: 0.062, SC: 0.538
Iteration: 440, D Loss: 0.594, G Loss: 0.690, KL: 0.048, SC: 0.673
Iteration: 450, D Loss: 0.598, G Loss: 0.726, KL: 0.051, SC: 0.603
Iteration: 460, D Loss: 0.589, G Loss: 0.718, KL: 0.047, SC: 0.646
Iteration: 470, D Loss: 0.619, G Loss: 0.670, KL: 0.053, SC: 0.613
Iteration: 480, D Loss: 0.605, G Loss: 0.689, KL: 0.040, SC: 0.694
Iteration: 490, D Loss: 0.621, G Loss: 0.682, KL: 0.027, SC: 0.810
Iteration: 500, D Loss: 0.543, G Loss: 0.802, KL: 0.050, SC: 0.629
Iteration: 510, D Loss: 0.592, G Loss: 0.729, KL: 0.040, SC: 0.698
Iteration: 520, D Loss: 0.587, G Loss: 0.742, KL: 0.040, SC: 0.691
Iteration: 530, D Loss: 0.629, G Loss: 0.642, KL: 0.036, SC: 0.725
Iteration: 540, D Loss: 0.607, G Loss: 0.724, KL: 0.042, SC: 0.628
Iteration: 550, D Loss: 0.603, G Loss: 0.686, KL: 0.047, SC: 0.636
Iteration: 560, D Loss: 0.584, G Loss: 0.780, KL: 0.042, SC: 0.646
Iteration: 570, D Loss: 0.588, G Loss: 0.706, KL: 0.040, SC: 0.674
Iteration: 580, D Loss: 0.596, G Loss: 0.752, KL: 0.028, SC: 0.767
Iteration: 590, D Loss: 0.591, G Loss: 0.733, KL: 0.039, SC: 0.709
Iteration: 600, D Loss: 0.598, G Loss: 0.728, KL: 0.029, SC: 0.764
Iteration: 610, D Loss: 0.633, G Loss: 0.724, KL: 0.048, SC: 0.624
Iteration: 620, D Loss: 0.590, G Loss: 0.774, KL: 0.039, SC: 0.610
Iteration: 630, D Loss: 0.654, G Loss: 0.667, KL: 0.031, SC: 0.753
Iteration: 640, D Loss: 0.597, G Loss: 0.718, KL: 0.048, SC: 0.525
Iteration: 650, D Loss: 0.603, G Loss: 0.722, KL: 0.054, SC: 0.521
Iteration: 660, D Loss: 0.587, G Loss: 0.760, KL: 0.048, SC: 0.594
Iteration: 670, D Loss: 0.544, G Loss: 0.801, KL: 0.049, SC: 0.635
Iteration: 680, D Loss: 0.611, G Loss: 0.745, KL: 0.045, SC: 0.559
Iteration: 690, D Loss: 0.618, G Loss: 0.715, KL: 0.054, SC: 0.659
Iteration: 700, D Loss: 0.560, G Loss: 0.645, KL: 0.053, SC: 0.577
Iteration: 710, D Loss: 0.742, G Loss: 0.775, KL: 0.064, SC: 0.692
Iteration: 720, D Loss: 0.618, G Loss: 0.706, KL: 0.039, SC: 0.686
Iteration: 730, D Loss: 0.767, G Loss: 0.791, KL: 0.053, SC: 0.674
Iteration: 740, D Loss: 0.683, G Loss: 0.681, KL: 0.034, SC: 0.669
Iteration: 750, D Loss: 0.635, G Loss: 0.657, KL: 0.016, SC: 0.864
Iteration: 760, D Loss: 0.773, G Loss: 0.552, KL: 0.043, SC: 0.740
Iteration: 770, D Loss: 0.621, G Loss: 0.703, KL: 0.022, SC: 0.811
Iteration: 780, D Loss: 0.621, G Loss: 0.802, KL: 0.046, SC: 0.726
Iteration: 790, D Loss: 0.638, G Loss: 0.756, KL: 0.047, SC: 0.700
Iteration: 800, D Loss: 0.545, G Loss: 0.829, KL: 0.034, SC: 0.726"""
# 修复正则：包含负数（如 SC: -0.208）
pattern = r"Iteration: (\d+), D Loss: ([\d.]+), G Loss: ([\d.]+), KL: ([\d.]+), SC: ([\-\d.]+)"
parsed = re.findall(pattern, data)
df = pd.DataFrame(parsed, columns=["Iteration", "D Loss", "G Loss", "KL", "SC"]).astype(float)

# 设置图形风格和大小
plt.figure(figsize=(14, 8))
plt.style.use("default")  # 不使用 ggplot，避免自动紫色

# 绘制曲线并自定义颜色
plt.plot(df["Iteration"], df["D Loss"], label="D Loss", color="#1f77b4", linewidth=2)
plt.plot(df["Iteration"], df["G Loss"], label="G Loss", color="#ff7f0e", linewidth=2)
plt.plot(df["Iteration"], df["KL"], label="KL Divergence", color="#2ca02c", linewidth=2)
plt.plot(df["Iteration"], df["SC"], label="SC Score", color="#d62728", linewidth=2)

# 图形美化
plt.title("Training Metrics Over Iterations", fontsize=20)
plt.xlabel("Iteration", fontsize=16)
plt.ylabel("Metric Value", fontsize=16)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.3)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()

plt.show()