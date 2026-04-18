from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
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

# 1. 定义数据 (根据图片中的数值精确录入)
# 矩阵数据: 行代表 True Labels, 列代表 Predicted Labels
data = np.array([
    [2457, 1285, 673, 104],
    [2133, 2762, 1489, 145],
    [520,  786,  965,  79],
    [123,  137,  186,  967]
])

# 2. 定义标签
labels = ["No Risk", "Ideation", "Behavior", "Attempt"]

# 3. 设置画布大小 (根据图片比例调整)
plt.figure(figsize=(10, 8))

# 4. 绘制热力图 (Heatmap)
# cmap="YlGnBu" 是图片中使用的黄-绿-蓝配色方案
# annot=True 显示数值
# fmt='d' 确保数值显示为整数，而不是科学计数法
# annot_kws={'size': 14} 设置方块内数字的字体大小
# cbar=True 显示右侧颜色条
ax = sns.heatmap(data, annot=True, fmt='d', cmap='YlGnBu', 
                 xticklabels=labels, yticklabels=labels,
                 annot_kws={'size': 14}, cbar=True)

# 5. 调整标题和坐标轴标签
# 设置标题
plt.title("Confusion Matrix for Suicide Risk Assessment", fontsize=16, pad=20)

# 设置 X 轴和 Y 轴的大标签
plt.xlabel("Predicted Labels", fontsize=14)
plt.ylabel("True Labels", fontsize=14)

# 6. 调整刻度标签 (Ticks)
# X 轴标签旋转 45 度，并在右侧对齐，以匹配图片样式
ax.set_xticklabels(labels, rotation=45, ha='center', fontsize=12)
# Y 轴标签水平显示 (0 度)
ax.set_yticklabels(labels, rotation=0, fontsize=12)

# 7. 防止布局被裁剪 (紧凑布局)
plt.tight_layout()

# 8. 保存为PDF矢量图到figures目录
out_path = Path(__file__).resolve().parents[1] / "figures" / "confusion.pdf"
out_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_path, bbox_inches="tight", facecolor="white", format="pdf")
print(f"混淆矩阵已保存到: {out_path}")
# 如需预览可取消下一行注释
# plt.show()