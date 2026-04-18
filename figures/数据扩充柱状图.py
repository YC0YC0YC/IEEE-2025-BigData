from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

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
    # 数据
    labels = ["(0)indicator", "(1)ideation", "(2)behavior", "(3)attempt"]
    original_counts = [2480, 3536, 1019, 348]
    method2_counts = [718, 1887, 931, 186]  # 方法2：外部数据增强
    method1_counts = [0, 0, 0, 1044]  # 方法1：回译数据增强 (348*3=1044)
    
    # 计算总的增加数量
    total_increased = [method1 + method2 for method1, method2 in zip(method1_counts, method2_counts)]

    # 百分比（右轴）- 等级3需要加上方法1的300%增长
    increase_rates = []
    for i, (org, method1, method2) in enumerate(zip(original_counts, method1_counts, method2_counts)):
        if i == 3:  # 等级3：原始348 + 方法1(1044) + 方法2(186) = 1578，增长354.0%
            total_new = org + method1 + method2
            increase_rates.append((total_new - org) / org * 100.0)
        else:  # 其他等级：只有方法2的增长
            increase_rates.append(method2 / org * 100.0)

    # 样式 - IEEE风格颜色
    base_color = "#4C78A8"      # 原始数据 - 蓝色
    method1_color = "#72B7B2"  # 方法1回译增强 - 青色
    method2_color = "#F58518"  # 方法2外部增强 - 橙色
    line_color = "#E45756"     # 增长线 - 红色

    # # 样式 - 优化后的专业配色方案 (基于 Tableau)
    # base_color = "#1f77b4"      # 原始数据 - 专业蓝
    # method1_color = "#2ca02c"  # 方法1回译增强 - 清晰绿
    # method2_color = "#ff7f0e"  # 方法2外部增强 - 活力橙
    # line_color = "#d62728"     # 增长线 - 醒目红

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    x_positions = list(range(len(labels)))
    bar_width = 0.6

    # 堆叠柱：原始数据 + 方法1增强 + 方法2增强
    ax.bar(
        x_positions,
        original_counts,
        width=bar_width,
        color=base_color,
        label="Original Data",
    )
    ax.bar(
        x_positions,
        method1_counts,
        width=bar_width,
        bottom=original_counts,
        color=method1_color,
        label="Method 1: Back-translation Augmentation",
    )
    ax.bar(
        x_positions,
        method2_counts,
        width=bar_width,
        bottom=[org + method1 for org, method1 in zip(original_counts, method1_counts)],
        color=method2_color,
        label="Method 2: External Data Augmentation",
    )

    # 左轴（数量）
    ax.set_ylabel("Count")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)

    # 右轴（增加百分比）
    ax2 = ax.twinx()
    ax2.plot(
        x_positions,
        increase_rates,
        color=line_color,
        marker="o",
        linewidth=2.0,
        markersize=5.5,
        label="Increase Rate",
    )
    ax2.set_ylabel("Increase (%)")
    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    
    # 添加数值标签显示增长百分比 - 确保使用Times New Roman
    for i, (rate, label) in enumerate(zip(increase_rates, labels)):
        ax2.text(i, rate + 5, f'{rate:.1f}%', ha='center', va='bottom', 
                fontsize=9, fontweight='bold', color=line_color, fontfamily='Times New Roman')

    # 标题与图例
    ax.set_title("Dataset Augmentation: Original vs Enhanced with Growth Rate")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="upper left", frameon=True, fancybox=True, shadow=True)

    # 保存为PDF矢量图到figures目录
    out_path = Path(__file__).resolve().parents[1] / "figures" / "data_augement_percentage.pdf"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", facecolor="white", format="pdf")
    print(f"数据扩充柱状图已保存到: {out_path}")
    # 如需预览请取消下一行注释
    # plt.show()


if __name__ == "__main__":
    main()


