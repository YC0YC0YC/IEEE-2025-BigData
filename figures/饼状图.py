from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib

# Use Type 1 fonts for IEEE PDF eXpress compatibility
# 42 = TrueType outlines, recommended for embedding
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# IMPORTANT: must be False so fonts are actually embedded, not treated as core fonts
matplotlib.rcParams['pdf.use14corefonts'] = False

# Font family configuration: Times New Roman (with safe fallbacks)
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']

matplotlib.rcParams['axes.unicode_minus'] = False  # Avoid minus sign issues


def format_autopct(values):
    total = sum(values)

    def _inner(pct):
        if pct <= 0:
            return ""
        absolute = int(round(pct * total / 100.0))
        return f"{pct:.1f}%\n({absolute})"

    return _inner


def main() -> None:
    labels = ["(0)indicator", "(1)ideation", "(2)behavior", "(3)attempt"]
    sizes = [2480, 3536, 1019, 348]

    # 精选配色（高对比且柔和）
    colors = [
        "#4C78A8",  # 蓝
        "#F58518",  # 橙
        "#54A24B",  # 绿
        "#E45756",  # 红
    ]

    # 取消突出效果
    explode = [0.0, 0.0, 0.0, 0.0]

    fig, ax = plt.subplots(figsize=(7, 7))
    plt.rcParams.update({
        "axes.edgecolor": "#EEEEEE",
        "axes.titleweight": "bold",
        "axes.titlesize": 14,
    })

    wedges, texts, autotexts = ax.pie(
        sizes,
        colors=colors,
        explode=explode,
        startangle=140,
        counterclock=False,
        autopct=format_autopct(sizes),
        pctdistance=0.75,
        wedgeprops={"linewidth": 1.5, "edgecolor": "white", "width": 0.42},  # 甜甜圈样式
        textprops={"color": "#333333", "fontsize": 10, "fontweight": "medium"},
    )
    
    # 美化百分比文本 - 确保使用Times New Roman
    for autotext in autotexts:
        autotext.set_color("#1a1a1a")
        autotext.set_fontweight("semibold")
        autotext.set_fontfamily('Times New Roman')

    # 图例（颜色映射）放到右侧：使用更大的彩色圆点
    custom_handles = [
        Line2D([0], [0], marker="o", linestyle="None",
               markerfacecolor=c, markeredgecolor="none", markersize=14)
        for c in colors
    ]
    legend = ax.legend(
        handles=custom_handles,
        labels=labels,
        title="Risk Level",
        loc="center left",
        bbox_to_anchor=(1.05, 0.5),
        frameon=True,
        fancybox=True,
        shadow=True,
        framealpha=0.95,
        fontsize=12,
        handlelength=0.5,
        handletextpad=1.5,
        borderaxespad=1.5,
        borderpad=1.0,
        columnspacing=1.5,
        edgecolor="#CCCCCC",
    )
    legend.get_title().set_fontsize(12)
    legend.get_title().set_fontweight("bold")
    legend.get_title().set_fontfamily('Times New Roman')
    # 确保图例文本也使用Times New Roman
    for text in legend.get_texts():
        text.set_fontfamily('Times New Roman')

    # 中心总计 - 美化样式
    total = sum(sizes)
    ax.text(0, 0, f"Total\n{total:,}", 
            va="center", ha="center", 
            fontsize=13, 
            color="#1a1a1a",
            fontweight="bold",
            fontfamily='Times New Roman',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#DDDDDD", alpha=0.9))

    ax.set_aspect("equal")

    # 保存为PDF矢量图到figures目录
    out_path = Path(__file__).resolve().parents[1] / "figures" / "original_data_pie.pdf"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", facecolor="white", format="pdf")
    print(f"饼状图已保存到: {out_path}")
    # 如需预览可取消下一行注释
    # plt.show()


if __name__ == "__main__":
    main()


