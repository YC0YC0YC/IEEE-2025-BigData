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

def main() -> None:
    # 性能数据 - 原始数据集 vs 增强后数据集
    metrics = ["F1", "MAE", "Kappa"]
    original_values = [0.3540, 0.7244, 0.2410]  # 原始数据集性能
    augmented_values = [0.5098, 0.6474, 0.4692]  # 增强后数据集性能
    
    # 计算改进百分比
    improvements = []
    for orig, aug in zip(original_values, augmented_values):
        if orig != 0:
            # F1和Kappa是越高越好，MAE是越低越好
            if metrics[original_values.index(orig)] == "MAE":
                improvement = (orig - aug) / orig * 100  # MAE下降是改进
            else:
                improvement = (aug - orig) / orig * 100  # F1和Kappa上升是改进
        else:
            improvement = 0
        improvements.append(improvement)
    
    # 样式设置 - 参考柱状图.py的颜色风格
    base_color = "#4C78A8"  # 原始数据 - 蓝色
    improved_color = "#F58518"  # 改进后数据 - 橙色
    line_color = "#E45756"  # 改进线 - 红色
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=200)
    x_positions = np.arange(len(metrics))
    bar_width = 0.35
    
    # 绘制柱状图
    bars1 = ax.bar(
        x_positions - bar_width/2,
        original_values,
        width=bar_width,
        color=base_color,
        label="Original Dataset",
        alpha=0.8
    )
    
    bars2 = ax.bar(
        x_positions + bar_width/2,
        augmented_values,
        width=bar_width,
        color=improved_color,
        label="Augmented Dataset",
        alpha=0.8
    )
    
    # 添加数值标签 - 确保使用Times New Roman
    for i, (orig, aug) in enumerate(zip(original_values, augmented_values)):
        ax.text(i - bar_width/2, orig + 0.01, f'{orig:.4f}', 
                ha='center', va='bottom', fontsize=9, fontweight='bold', fontfamily='Times New Roman')
        ax.text(i + bar_width/2, aug + 0.01, f'{aug:.4f}', 
                ha='center', va='bottom', fontsize=9, fontweight='bold', fontfamily='Times New Roman')
    
    # 添加改进箭头和百分比
    for i, (orig, aug, improvement) in enumerate(zip(original_values, augmented_values, improvements)):
        if metrics[i] == "MAE":
            # MAE下降是改进，箭头向下
            arrow_y = max(orig, aug) + 0.05
            ax.annotate('', xy=(i, arrow_y - 0.02), xytext=(i, arrow_y),
                       arrowprops=dict(arrowstyle='-|>', color=line_color, lw=2))
            ax.text(i, arrow_y + 0.02, f'{improvement:.1f}%', 
                   ha='center', va='bottom', fontsize=10, fontweight='bold', color=line_color, fontfamily='Times New Roman')
        else:
            # F1和Kappa上升是改进，箭头向上
            arrow_y = max(orig, aug) + 0.05
            ax.annotate('', xy=(i, arrow_y), xytext=(i, arrow_y - 0.02),
                       arrowprops=dict(arrowstyle='-|>', color=line_color, lw=2))
            ax.text(i, arrow_y + 0.02, f'+{improvement:.1f}%', 
                   ha='center', va='bottom', fontsize=10, fontweight='bold', color=line_color, fontfamily='Times New Roman')
    
    # 设置坐标轴
    ax.set_xlabel('Performance Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_xticks(x_positions)
    ax.set_xticklabels(metrics, fontsize=11)
    
    # 设置y轴范围
    max_val = max(max(original_values), max(augmented_values))
    ax.set_ylim(0, max_val * 1.2)
    
    # 添加网格
    ax.grid(axis='y', linestyle='--', linewidth=0.6, alpha=0.4)
    
    # 添加图例
    ax.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
    
    # 设置标题
    ax.set_title('Performance Comparison: Original vs Augmented Dataset', 
                fontsize=14, fontweight='bold', pad=20)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片为PDF矢量图
    out_path = Path(__file__).resolve().parents[1] / "figures" / "performance_comparison.pdf"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches='tight', facecolor='white', format='pdf')
    print(f"性能对比图已保存到: {out_path}")
    
    # 如需预览请取消下一行注释
    # plt.show()

if __name__ == "__main__":
    main()
