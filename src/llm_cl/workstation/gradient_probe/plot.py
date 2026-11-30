import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# 每行依次为 AGN_before, score_before, AGN_after, score_after
data = {
    "Math": (1.710137758118001e-08, 4.265, 2.562846579304257e-08, 11.185),
    "Translation": (4.4666557543238857e-08, 4.18, 1.8063075375320334e-08, 26.61),
    "Clinical": (9.343189070743622e-08, 4.12, 7.038716415524694e-08, 6.47),
    "Code": (6.718397841126872e-08, 2.19, 9.36278260239667e-08, 7.28),
}

colors = {
    "Math": "#0072B2",
    "Translation": "#D55E00",
    "Clinical": "#009E73",
    "Code": "#CC79A7",
}

fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")

for task, (x_before, y_before, x_after, y_after) in data.items():
    color = colors[task]
    x_before *= 1e8
    x_after *= 1e8

    ax.plot(
        [x_before, x_after], [y_before, y_after],
        color="black", linestyle="--", linewidth=1, zorder=1,
    )
    ax.scatter(x_before, y_before, color=color, marker="o", s=70, label=task, zorder=3)
    ax.scatter(x_after, y_after, color=color, marker="^", s=80, zorder=3)

task_legend = ax.legend(loc="upper right", frameon=False)
ax.add_artist(task_legend)

ax.legend(
    handles=[
        Line2D([], [], marker="o", color="0.35", linestyle="none", label="Before"),
        Line2D([], [], marker="^", color="0.35", linestyle="none", label="After"),
    ],
    loc="center right",
    frameon=False,
)

ax.set_xlabel(r"AGN ($\times 10^{-8}$)")
ax.set_ylabel("Evaluation score")
ax.set_axisbelow(True)
ax.grid(alpha=0.2)

fig.savefig("agn_score_scatter.png", dpi=300)
plt.show()