from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Use Type 1 fonts for IEEE PDF eXpress compatibility
# 42 = TrueType outlines, recommended for embedding
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# IMPORTANT: must be False so fonts are actually embedded, not treated as core fonts
matplotlib.rcParams['pdf.use14corefonts'] = False

# Font family configuration: Times New Roman (with safe fallbacks)
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']

matplotlib.rcParams['axes.unicode_minus'] = False  # Avoid minus sign issues

# ======================================================
# 轮次 (横坐标)
epochs = np.arange(1, 21)

train_losses = {
    'fold1': [0.8530, 0.6997, 0.6401, 0.5722, 0.5359, 0.4924, 0.4578, 0.4264, 0.4079, 0.3781, 0.3562, 0.3300, 0.3153, 0.3011, 0.2875, 0.2809, 0.2641, 0.2571, 0.2628, 0.2666],
    'fold2': [0.8466, 0.6991, 0.6331, 0.5644, 0.5167, 0.4750, 0.4542, 0.4221, 0.3938, 0.3722, 0.3567, 0.3377, 0.3204, 0.3083, 0.2948],
    'fold3': [0.8502, 0.7007, 0.621, 0.5672, 0.5092, 0.4849, 0.44, 0.4197, 0.3915, 0.3715, 0.3462, 0.3208, 0.3114, 0.2942, 0.2773, 0.27, 0.2558, 0.2598, 0.2554, 0.257],
    'fold4': [0.8551, 0.6742, 0.6296, 0.5623, 0.5228, 0.5015, 0.4781, 0.4405, 0.4238, 0.3934, 0.3687, 0.3605, 0.3370, 0.3223, 0.3142, 0.3018, 0.2963, 0.2843, 0.2804, 0.2749],
    'fold5': [0.8531, 0.6888, 0.6279, 0.5701, 0.5328, 0.4845, 0.4569, 0.4209, 0.4052, 0.3819, 0.3555, 0.3314, 0.3198, 0.2984, 0.2856, 0.2761]
}
val_f1_scores = {
    'fold1': [0.3644, 0.3225, 0.3696, 0.3985, 0.3883, 0.4107, 0.4369, 0.4484, 0.4977, 0.4993, 0.4877, 0.4817, 0.4952, 0.5162, 0.5031, 0.5175, 0.5127, 0.5149, 0.5184, 0.5170],
    'fold2': [0.3447, 0.3486, 0.3161, 0.3759, 0.4359, 0.3989, 0.4521, 0.4573, 0.4862, 0.5156, 0.4916, 0.4871, 0.5031, 0.5070, 0.5001],
    'fold3': [0.2843, 0.3665, 0.3561, 0.4467, 0.4164, 0.3902, 0.4482, 0.4890, 0.4823, 0.4876, 0.4961, 0.4950, 0.4928, 0.5038, 0.5016, 0.5036, 0.5034, 0.5058, 0.5057, 0.5049],
    'fold4': [0.3208, 0.3041, 0.3578, 0.3713, 0.4149, 0.3908, 0.3646, 0.4380, 0.4741, 0.4328, 0.4689, 0.4717, 0.4762, 0.4794, 0.4845, 0.4961, 0.4841, 0.4924, 0.4961, 0.4987],
    'fold5': [0.2709, 0.3747, 0.3662, 0.3238, 0.3749, 0.4243, 0.4017, 0.5064, 0.5020, 0.4880, 0.5272, 0.5174, 0.5035, 0.5144, 0.5190, 0.5250]
}
val_mae_scores = {
    'fold1': [0.8751, 0.9939, 0.8704, 0.7813, 0.8329, 0.7938, 0.7725, 0.7712, 0.6720, 0.6865, 0.6834, 0.7000, 0.6956, 0.6321, 0.6595, 0.6166, 0.6304, 0.6284, 0.6261, 0.6257],
    'fold2': [0.8913, 0.9413, 0.9922, 0.8417, 0.7596, 0.8221, 0.7583, 0.7650, 0.7083, 0.6452, 0.6962, 0.6938, 0.6587, 0.6475, 0.6654],
    'fold3': [1.0533, 0.8727, 0.9288, 0.7643, 0.8059, 0.8420, 0.7603, 0.7049, 0.7201, 0.7124, 0.6735, 0.6911, 0.6715, 0.6580, 0.6563, 0.6431, 0.6516, 0.6485, 0.6489, 0.6509],
    'fold4': [0.9440, 1.0020, 0.8747, 0.8923, 0.7741, 0.8032, 0.8477, 0.7542, 0.7134, 0.7735, 0.7245, 0.7157, 0.7076, 0.7059, 0.6965, 0.6837, 0.6951, 0.6823, 0.6691, 0.6698],
    'fold5': [1.0749, 0.8555, 0.8788, 1.0101, 0.8646, 0.8396, 0.8062, 0.6675, 0.6597, 0.6992, 0.6172, 0.6556, 0.6756, 0.6567, 0.6448, 0.6253]
}
val_kappa_scores = {
    'fold1': [0.3478, 0.2213, 0.3786, 0.4500, 0.4032, 0.4316, 0.4328, 0.4211, 0.4772, 0.4671, 0.4704, 0.4642, 0.4414, 0.4848, 0.4724, 0.4901, 0.4876, 0.4876, 0.4872, 0.4871],
    'fold2': [0.3577, 0.2766, 0.2934, 0.3956, 0.4383, 0.4032, 0.4243, 0.4102, 0.4530, 0.4703, 0.4523, 0.4508, 0.4548, 0.4634, 0.4522],
    'fold3': [0.2155, 0.3625, 0.3122, 0.4363, 0.4106, 0.3985, 0.4387, 0.4467, 0.4441, 0.4393, 0.4670, 0.4606, 0.4769, 0.4661, 0.4716, 0.4782, 0.4712, 0.4723, 0.4747, 0.4723],
    'fold4': [0.2897, 0.2930, 0.3682, 0.3425, 0.4304, 0.4173, 0.3985, 0.4351, 0.4404, 0.4205, 0.4232, 0.4377, 0.4376, 0.4389, 0.4271, 0.4404, 0.4355, 0.4468, 0.4498, 0.4502],
    'fold5': [0.1862, 0.3668, 0.3724, 0.2196, 0.3854, 0.3569, 0.4209, 0.4623, 0.4869, 0.4493, 0.4894, 0.4733, 0.4622, 0.4758, 0.4667, 0.4843]
}


# ======================================================
# 辅助绘图函数
def plot_metric(ax, metric_dict, title, ylabel):
    for fold, metrics in metric_dict.items():
        current_epochs = epochs[:len(metrics)]
        ax.plot(current_epochs, metrics, marker='o', markersize=3, linewidth=1.2, label=fold)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(axis='both', labelsize=10)

# ======================================================
# 创建 2×2 子图（共享 x、y 轴）
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=False)
axes = axes.flatten()

# 各子图绘制
plot_metric(axes[0], train_losses, "Training Loss", "Loss")
plot_metric(axes[1], val_f1_scores, "Validation Macro F1", "F1 Score")
plot_metric(axes[2], val_mae_scores, "Validation MAE", "MAE")
plot_metric(axes[3], val_kappa_scores, "Validation Quadratic Kappa", "Kappa")

# ======================================================
# 共享横轴标签
for ax in axes:
    ax.set_xlabel("Epoch", fontsize=11)

# 添加整体标题
fig.suptitle("Cross-Validation Performance Across Folds", fontsize=15, fontweight='bold')

# 提取所有线条和标签来创建统一图例
lines, labels = axes[0].get_legend_handles_labels()
fig.legend(lines, labels, loc='lower center', ncol=5, fontsize=10, title="Cross-Validation Folds", title_fontsize=11)

# 调整布局
plt.tight_layout(rect=[0, 0.07, 1, 0.95])  # 给下方图例和上方标题留空间

# 保存为PDF矢量图到figures目录
out_path = Path(__file__).resolve().parents[1] / "figures" / "all_metrics_shared_subplot.pdf"
out_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_path, format='pdf', bbox_inches='tight', facecolor='white')
print(f"训练曲线图已保存到: {out_path}")
# 如需预览可取消下一行注释
# plt.show()
