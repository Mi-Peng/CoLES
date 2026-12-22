import json, sys
from pathlib import Path
FIGURES = Path(__file__).resolve().parents[6] / "output/figures/cl_cosine/step_evals"
FIGURES.mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p = Path(sys.argv[1]); D = json.loads(p.read_text())
L = {"02_math": 782, "03_function_call": 782, "04_translation": 782, "05_planning": 157, "06_code": 781}
S = list(D); x0 = {}; c = 0
for s in S: x0[s] = c; c += L[s]
T = D["06_code"]["tasks"]
N = {"function_call": "function call"}
fig, ax = plt.subplots(len(T), 1, figsize=(8, 9.6), sharex=True, facecolor="#fcfcfb")
for a, t in zip(ax, T):
    xs, ys = [], []
    for s in S:
        if t not in D[s]["tasks"]: continue
        i = D[s]["tasks"].index(t)
        for n, v in D[s]["points"]:
            if n == "start" and xs: continue
            xs.append(x0[s] + (0 if n == "start" else L[s] if n == "end" else n)); ys.append(v[i])
    a.set_facecolor("#fcfcfb")
    for k, s in enumerate(S):
        if k % 2 == 0: a.axvspan(x0[s], x0[s] + L[s], color="#f0efec", lw=0)
    a.plot(xs, ys, color="#2a78d6", lw=2, marker="o", ms=4.5, mec="#fcfcfb", mew=0.8, clip_on=False, zorder=3)
    a.annotate(f"{ys[0]:.1f}", (xs[0], ys[0]), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color="#0b0b0b")
    a.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9, color="#0b0b0b")
    top = max(ys) * 1.15; a.set_ylim(0, top); a.set_xlim(-170 if t == T[0] else -170, c + 130)
    a.set_title(N.get(t, t) + " score", loc="left", fontsize=10.5, color="#0b0b0b", pad=14 if t == T[0] else 5)
    a.tick_params(colors="#52514e", labelsize=8.5, length=0); a.grid(axis="y", color="#e1e0d9", lw=0.7); a.set_axisbelow(True)
    for sp in a.spines.values(): sp.set_visible(False)
    a.spines["bottom"].set_visible(True); a.spines["bottom"].set_color("#c3c2b7")
for s in S:
    ax[0].annotate("training " + {"03_function_call": "function call", "05_planning": "plan."}.get(s, s[3:]) if s != "05_planning" else "planning", (x0[s] + L[s] / 2, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color="#52514e")
ax[-1].set_xlabel("training step, counted from the start of the math stage", fontsize=9, color="#52514e")
fig.suptitle("Llama3B seq-full: scores of earlier tasks during later training", x=0.07, ha="left", fontsize=12, color="#0b0b0b")
fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(FIGURES / p.with_suffix(".png").name, dpi=150)
