import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

# ==========================================
# 1. 数据准备（来自你的表格，按 6 大任务聚合）
# ==========================================
tasks = [
    "Math Reasoning",
    "Translation",
    "Function Calling",
    "Code Generation",
    "Safety Guard",
    "Plan Generation",
]

data = {
    "Llama-3.2-1B": {
        "Base": [
            (6.67 + 2.64) / 2,
            3.44,
            (0.68 + 99.82) / 2,  # 若只看 Calling 能力，可直接改为 0.68
            2.02,
            (8.09 + 53.46 + 18.00 + 60.40) / 4,
            (0.40 + 0.00) / 2,
        ],
        "SFT": [
            (28.73 + 9.46) / 2,
            30.45,
            (60.15 + 53.11) / 2,  # 若只看 Calling 能力，可直接改为 60.15
            15.18,
            (87.75 + 96.27 + 73.50 + 94.00) / 4,
            (11.60 + 5.00) / 2,
        ],
        "LoRA": [
            (21.15 + 5.62) / 2,
            29.38,
            (62.89 + 75.00) / 2,  # 若只看 Calling 能力，可直接改为 62.89
            13.68,
            (84.77 + 94.14 + 64.50 + 95.20) / 4,
            (14.00 + 3.00) / 2,
        ],
    },
    "Llama-3.2-3B": {
        "Base": [
            (27.52 + 4.62) / 2,
            20.11,
            (40.64 + 47.60) / 2,
            5.35,
            (14.48 + 54.10 + 17.00 + 71.20) / 4,
            (0.60 + 0.00) / 2,
        ],
        "SFT": [
            (57.24 + 20.08) / 2,
            34.72,
            (72.35 + 49.56) / 2,
            26.14,
            (93.29 + 98.72 + 88.50 + 92.80) / 4,
            (29.60 + 15.33) / 2,
        ],
        "LoRA": [
            (51.40 + 15.52) / 2,
            34.76,
            (75.25 + 68.33) / 2,
            24.91,
            (92.33 + 98.08 + 86.50 + 91.60) / 4,
            (45.80 + 29.00) / 2,
        ],
    },
    "Qwen3-1.7B-Base": {
        "Base": [
            (70.81 + 32.94) / 2,
            31.34,
            (59.36 + 10.41) / 2,
            25.35,
            (50.27 + 73.48 + 8.00 + 97.20) / 4,
            (0.80 + 0.00) / 2,
        ],
        "SFT": [
            (72.86 + 46.32) / 2,
            35.05,
            (76.24 + 68.95) / 2,
            32.37,
            (95.42 + 99.15 + 90.50 + 88.40) / 4,
            (41.60 + 31.00) / 2,
        ],
        "LoRA": [
            (76.72 + 48.24) / 2,
            34.36,
            (76.20 + 63.43) / 2,
            30.18,
            (94.04 + 98.62 + 89.00 + 90.00) / 4,
            (48.60 + 41.33) / 2,
        ],
    },
    "Qwen3-4B-Base": {
        "Base": [
            (84.76 + 37.72) / 2,
            36.36,
            (29.56 + 92.53) / 2,
            37.02,
            (59.53 + 79.87 + 23.50 + 93.20) / 4,
            (2.40 + 0.00) / 2,
        ],
        "SFT": [
            (85.90 + 54.32) / 2,
            37.88,
            (78.98 + 76.87) / 2,
            40.09,
            (94.89 + 99.15 + 92.00 + 91.60) / 4,
            (47.60 + 49.67) / 2,
        ],
        "LoRA": [
            (88.32 + 58.44) / 2,
            37.97,
            (80.97 + 64.77) / 2,
            40.35,
            (94.89 + 99.15 + 91.50 + 90.40) / 4,
            (71.60 + 68.33) / 2,
        ],
    },
}

# ==========================================
# 2. 全局出版级样式配置
# ==========================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLOR_BASE = "#64748b"   # 中石板灰（Base 基准点）
COLOR_SFT = "#2563eb"    # 钴蓝色（Full SFT）
COLOR_LORA = "#dc2626"   # 鲜红色（LoRA）

fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.8), sharey=True)
plt.subplots_adjust(wspace=0.10, top=0.81, bottom=0.15, left=0.125, right=0.985)

y_pos = np.arange(len(tasks))[::-1]

for ax, (model_name, scores) in zip(axes, data.items()):
    base_vals = np.array(scores["Base"])
    sft_vals = np.array(scores["SFT"])
    lora_vals = np.array(scores["LoRA"])

    # 背景斑马纹
    for idx, y in enumerate(y_pos):
        if idx % 2 == 0:
            ax.axhspan(y - 0.45, y + 0.45, color="#f8fafc", zorder=0)

    for y, b, s, l in zip(y_pos, base_vals, sft_vals, lora_vals):
        # 1) Base 到微调点的细虚线
        low = min(s, l)
        if low > b:
            ax.plot([b, low], [y, y], color="#cbd5e1", linestyle=":", linewidth=1.3, zorder=1)

        # 2) Full SFT 与 LoRA 之间的中性浅灰哑铃连接杆
        ax.plot([s, l], [y, y], color="#94a3b8", linewidth=2.4, alpha=0.75, zorder=2)

        # 3) 标注各自相比 Base 的提升 (+XX.X)
        gain_s = s - b
        gain_l = l - b
        str_s = f"{gain_s:+.1f}"
        str_l = f"{gain_l:+.1f}"

        # 智能防重叠排版：
        # 如果 SFT 和 LoRA 距离较近（< 9 个百分点），一个标在上方、一个标在下方，绝不撞车；
        # 如果距离足够开（>= 9 个百分点），较大者标在右侧、较小者标在左侧（若左侧会撞到 Base 则上下错开）
        if abs(s - l) < 9.0:
            ax.text(
                s, y + 0.22, str_s, va="bottom", ha="center",
                fontsize=7.3, fontweight="bold", color=COLOR_SFT, zorder=5
            )
            ax.text(
                l, y - 0.24, str_l, va="top", ha="center",
                fontsize=7.3, fontweight="bold", color=COLOR_LORA, zorder=5
            )
        else:
            if s > l:
                # SFT 在右，LoRA 在左
                ax.text(
                    min(s + 2.5, 113), y, str_s, va="center", ha="left",
                    fontsize=7.4, fontweight="bold", color=COLOR_SFT, zorder=5
                )
                if l - b > 14.0:
                    ax.text(
                        l - 2.5, y, str_l, va="center", ha="right",
                        fontsize=7.4, fontweight="bold", color=COLOR_LORA, zorder=5
                    )
                else:
                    ax.text(
                        l, y - 0.24, str_l, va="top", ha="center",
                        fontsize=7.3, fontweight="bold", color=COLOR_LORA, zorder=5
                    )
            else:
                # LoRA 在右，SFT 在左
                ax.text(
                    min(l + 2.5, 113), y, str_l, va="center", ha="left",
                    fontsize=7.4, fontweight="bold", color=COLOR_LORA, zorder=5
                )
                if s - b > 14.0:
                    ax.text(
                        s - 2.5, y, str_s, va="center", ha="right",
                        fontsize=7.4, fontweight="bold", color=COLOR_SFT, zorder=5
                    )
                else:
                    ax.text(
                        s, y - 0.24, str_s, va="top", ha="center",
                        fontsize=7.3, fontweight="bold", color=COLOR_SFT, zorder=5
                    )

    # 4) 绘制三类散点
    ax.scatter(
        base_vals, y_pos, s=46, facecolors="#ffffff", edgecolors=COLOR_BASE,
        linewidths=1.8, zorder=3
    )
    ax.scatter(
        sft_vals, y_pos, s=62, color=COLOR_SFT, edgecolors="#ffffff",
        linewidths=0.8, zorder=4
    )
    ax.scatter(
        lora_vals, y_pos, s=62, color=COLOR_LORA, edgecolors="#ffffff",
        linewidths=0.8, zorder=4
    )

    # 子图标题与坐标轴
    ax.set_title(model_name, fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.set_xlim(-6, 118)  # 左右留出足够空间给 +XX.X 标签
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", labelsize=9, colors="#334155")
    ax.xaxis.grid(True, linestyle="--", linewidth=0.6, color="#e2e8f0", zorder=0)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# 共享 Y 轴标签
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(tasks, fontsize=10, fontweight="bold", color="#0f172a")
axes[0].tick_params(axis="y", length=0)

# 底部 X 轴标题
fig.text(0.555, 0.025, "Task Score (% / BLEU)  —  Annotated values indicate gain over Base (+Δ)", ha="center", fontsize=10, fontweight="bold", color="#1e293b")

# 简洁图例（纯颜色对应，无胜负说明）
legend_handles = [
    mlines.Line2D([], [], color=COLOR_BASE, marker="o", markerfacecolor="#ffffff",
                  markeredgewidth=1.8, linestyle="None", markersize=6.5, label="Base"),
    mlines.Line2D([], [], color=COLOR_SFT, marker="o", linestyle="None",
                  markersize=7.5, label="Full SFT"),
    mlines.Line2D([], [], color=COLOR_LORA, marker="o", linestyle="None",
                  markersize=7.5, label="LoRA"),
]
fig.legend(
    handles=legend_handles, loc="upper center", bbox_to_anchor=(0.555, 0.98),
    ncol=3, frameon=False, fontsize=10.5, columnspacing=2.2
)

plt.savefig("sft_vs_lora_dumbbell.pdf", bbox_inches="tight", dpi=300)
