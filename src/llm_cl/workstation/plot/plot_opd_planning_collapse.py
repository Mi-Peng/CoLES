"""Visual case study (#1: Instance #45) of Pure OPD (lambda_SFT = 0) action-loop collapse on PlanBench Blocksworld.

Combines:
  (Top)    Verbatim raw outputs of SeqFull vs. Pure OPD in the card style of dynamics_and_examples.pdf
           (PlanBench Blocksworld Instance #45, doc_id = 43).
  (Bottom) Two-track Blocksworld state-transition diagram in the exact visual style of figs/blocks.svg:
             1. SeqFull / Reference 4-step trajectory reaching Goal (check)
             2. Pure OPD trajectory with crimson circular Action Loop between Init and State 1 (1-2: O,R)
                followed by the 19x repeating circular Action Loop (3-43: B,O) -> Stuck / Fail (x)

Outputs:
  - /scratch/pawsey1015/pmi/llm_cl/output/figures/opd_planning_collapse.pdf
  - /scratch/pawsey1015/pmi/.gemini/antigravity/brain/4b310e5e-5094-4f73-898e-41bd47fcb903/opd_planning_collapse_v3.png

Usage:
    /software/projects/pawsey1015/pmi/miniconda3/envs/llm/bin/python plot_opd_planning_collapse.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = FIGURES

BLOCK_COLORS = {
    "R": "#e29587",  # muted coral-red
    "O": "#e3b27d",  # warm ochre-orange (matches blocks.svg block-a)
    "B": "#9bb1c8",  # slate-blue (matches blocks.svg block-c)
    "Y": "#e8d57e",  # soft warm yellow
}
BLOCK_EDGE = "#2c3e50"


def draw_rounded_box(ax, x, y, w, h, rx, facecolor, edgecolor, lw=1.1, ls="-", zorder=1):
    patch = FancyBboxPatch(
        (x + rx, y + rx),
        w - 2 * rx,
        h - 2 * rx,
        boxstyle=f"round,pad={rx},rounding_size={rx}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_block(ax, cx, by, size, letter, zorder=4):
    """Draw one square block centered horizontally at cx, with bottom at by."""
    rect = FancyBboxPatch(
        (cx - size / 2 + 0.8, by + 0.8),
        size - 1.6,
        size - 1.6,
        boxstyle="round,pad=0.8,rounding_size=1.4",
        facecolor=BLOCK_COLORS[letter],
        edgecolor=BLOCK_EDGE,
        linewidth=1.1,
        zorder=zorder,
    )
    ax.add_patch(rect)
    ax.text(
        cx,
        by + size / 2,
        letter,
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#0f172a",
        zorder=zorder + 0.2,
    )


def draw_state_card(
    ax,
    cx,
    y_bot,
    title,
    stacks,
    held=None,
    gripper_dx=0.0,
    status="normal",
    card_w=72.0,
    card_h=82.0,
):
    """Draw a Blocksworld state card matching figs/blocks.svg."""
    if status == "goal":
        fc, ec, tc, lw = "#f4fbf8", "#4ade80", "#15803d", 1.35
    elif status == "fail":
        fc, ec, tc, lw = "#fef2f2", "#f87171", "#b91c1c", 1.25
    else:
        fc, ec, tc, lw = "#f8fafc", "#cbd5e1", "#0f172a", 1.05

    x0 = cx - card_w / 2
    draw_rounded_box(ax, x0, y_bot, card_w, card_h, rx=4.8, facecolor=fc, edgecolor=ec, lw=lw, zorder=1)

    ax.text(
        cx,
        y_bot + card_h + 6.5,
        title,
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=tc,
        zorder=5,
    )

    ty = y_bot + 9.0
    tw = card_w - 14.0
    tx0, tx1 = cx - tw / 2, cx + tw / 2
    ax.plot([tx0, tx1], [ty, ty], color=BLOCK_EDGE, lw=1.35, solid_capstyle="round", zorder=3)
    for hx in np.linspace(tx0 + 2.0, tx1 - 1.5, 13):
        ax.plot([hx, hx - 2.6], [ty - 0.3, ty - 3.8], color="#64748b", lw=0.65, zorder=2)

    bsize = 13.5
    for dx, stk in stacks:
        for level, letter in enumerate(stk):
            draw_block(ax, cx + dx, ty + 0.5 + level * bsize, bsize, letter, zorder=4)

    gx = cx + gripper_dx
    gy_top = y_bot + card_h - 4.0
    gy_bar = gy_top - 4.2
    gy_tip = gy_bar - 9.5
    gw = 10.5
    ax.plot([gx, gx], [gy_top, gy_bar], color="#0f172a", lw=1.3, solid_capstyle="round", zorder=4)
    ax.plot(
        [gx - gw, gx - gw, gx + gw, gx + gw],
        [gy_tip, gy_bar, gy_bar, gy_tip],
        color="#0f172a",
        lw=1.3,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=4,
    )

    if held is not None:
        draw_block(ax, gx, gy_bar - bsize - 1.8, bsize, held, zorder=4.5)


def draw_straight_action(ax, x0, x1, y, label, color="#334155", sublabel=None):
    arrow = FancyArrowPatch(
        (x0, y),
        (x1, y),
        arrowstyle="-|>",
        mutation_scale=8.5,
        linewidth=1.35,
        color=color,
        shrinkA=0,
        shrinkB=0,
        zorder=5,
    )
    ax.add_patch(arrow)
    mx = 0.5 * (x0 + x1)
    ax.text(
        mx,
        y + 6.5,
        label,
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=color,
        zorder=6,
    )
    if sublabel:
        ax.text(
            mx,
            y - 7.5,
            sublabel,
            ha="center",
            va="center",
            fontsize=5.1,
            fontstyle="italic",
            color=color,
            zorder=6,
        )


def draw_circular_loop(ax, lcx, lcy, lrad, top_label, bot_label, mid_line1, mid_line2=None, mid_line3=None):
    """Draw a crimson geometric circular Action Loop node with clockwise top/bottom arcs."""
    circle_bg = mpatches.Circle((lcx, lcy), radius=lrad, facecolor="#fef2f2", edgecolor="none", zorder=2)
    ax.add_patch(circle_bg)

    for th_start, th_end in [(162.0, 22.0), (-18.0, -158.0)]:
        thetas = np.deg2rad(np.linspace(th_start, th_end, 60))
        ax.plot(
            lcx + lrad * np.cos(thetas),
            lcy + lrad * np.sin(thetas),
            color="#dc2626",
            lw=1.60,
            solid_capstyle="round",
            zorder=5,
        )
        te = np.deg2rad(th_end)
        te_prev = np.deg2rad(th_end + 10.0)
        head = FancyArrowPatch(
            (lcx + lrad * np.cos(te_prev), lcy + lrad * np.sin(te_prev)),
            (lcx + lrad * np.cos(te), lcy + lrad * np.sin(te)),
            arrowstyle="-|>",
            mutation_scale=8.6,
            linewidth=0.0,
            color="#dc2626",
            shrinkA=0,
            shrinkB=0,
            zorder=5.5,
        )
        ax.add_patch(head)

    ax.text(
        lcx,
        lcy + lrad + 7.2,
        top_label,
        ha="center",
        va="center",
        fontsize=5.6,
        fontweight="bold",
        color="#b91c1c",
        zorder=6,
    )
    ax.text(
        lcx,
        lcy - lrad - 7.2,
        bot_label,
        ha="center",
        va="center",
        fontsize=5.6,
        fontweight="bold",
        color="#b91c1c",
        zorder=6,
    )
    if mid_line3:
        ax.text(
            lcx,
            lcy + 8.6,
            mid_line1,
            ha="center",
            va="center",
            fontsize=5.6,
            fontweight="bold",
            color="#991b1b",
            zorder=6,
        )
        ax.text(
            lcx,
            lcy - 0.3,
            mid_line2,
            ha="center",
            va="center",
            fontsize=5.0,
            fontweight="semibold",
            color="#b91c1c",
            zorder=6,
        )
        ax.text(
            lcx,
            lcy - 8.9,
            mid_line3,
            ha="center",
            va="center",
            fontsize=5.0,
            fontweight="bold",
            color="#b91c1c",
            zorder=6,
        )
    elif mid_line2:
        ax.text(
            lcx,
            lcy + 4.9,
            mid_line1,
            ha="center",
            va="center",
            fontsize=5.7,
            fontweight="bold",
            color="#991b1b",
            zorder=6,
        )
        ax.text(
            lcx,
            lcy - 5.5,
            mid_line2,
            ha="center",
            va="center",
            fontsize=5.1,
            fontweight="semibold",
            color="#b91c1c",
            zorder=6,
        )
    else:
        ax.text(
            lcx,
            lcy,
            mid_line1,
            ha="center",
            va="center",
            fontsize=5.7,
            fontweight="bold",
            color="#991b1b",
            zorder=6,
        )


def main():
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }

    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(6.75, 3.55))
        fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
        ax.set_xlim(0, 675)
        ax.set_ylim(0, 355)
        ax.set_aspect("equal")
        ax.axis("off")

        # =====================================================================
        # PART 1 (TOP): Raw Model Outputs Card (dynamics_and_examples.pdf style)
        # =====================================================================
        draw_rounded_box(ax, 6, 329, 663, 21, rx=2.5, facecolor="#edf3fa", edgecolor="none", lw=0, zorder=1)
        ax.text(
            14,
            339.5,
            "PlanBench Blocksworld (#45)    Init: O on R; R, B, Y on table, hand empty    Goal: B on O and Y on B",
            ha="left",
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color="#0f172a",
            zorder=3,
        )

        ax.plot([324, 324], [236, 324], color="#cbd5e1", lw=0.8, zorder=2)

        # --- Left Column: SeqFull / Reference Raw Output ---
        ax.text(
            14, 317, "SeqFull (Reference Plan)", ha="left", va="center",
            fontsize=6.6, fontweight="bold", color="#1e4e79", zorder=3,
        )
        ax.text(
            315, 317, "Goal Reached \u2713", ha="right", va="center",
            fontsize=6.5, fontweight="bold", color="#15803d", zorder=3,
        )

        seq_lines = [
            ("1.", "pick up", " the blue block"),
            ("2.", "stack", " the blue block on top of the orange block"),
            ("3.", "pick up", " the yellow block"),
            ("4.", "stack", " the yellow block on top of the blue block"),
        ]
        for idx, (num, verb, rest) in enumerate(seq_lines):
            ly = 301 - idx * 14.5
            ax.text(14, ly, num, ha="left", va="center", fontsize=5.8, color="#64748b", family="monospace")
            is_pickup = verb == "pick up"
            if is_pickup:
                draw_rounded_box(ax, 27, ly - 5.2, 40.5, 10.4, rx=1.8, facecolor="#dcfce7", edgecolor="none", lw=0, zorder=2)
            ax.text(
                29.5, ly, verb, ha="left", va="center", fontsize=5.8,
                fontweight="bold" if is_pickup else "normal",
                color="#15803d" if is_pickup else "#1e293b",
                family="monospace", zorder=3,
            )
            off_x = 29.5 + (35.5 if is_pickup else 25.0)
            ax.text(off_x, ly, rest, ha="left", va="center", fontsize=5.8, color="#1e293b", family="monospace", zorder=3)

        # --- Right Column: Pure OPD Raw Output ---
        ax.text(
            334, 317, r"Pure OPD ($\lambda_{\mathrm{SFT}}=0$)", ha="left", va="center",
            fontsize=6.6, fontweight="bold", color="#1e4e79", zorder=3,
        )
        ax.text(
            664, 317, "Action-Loop Collapse (43 actions) \u2717", ha="right", va="center",
            fontsize=6.4, fontweight="bold", color="#b91c1c", zorder=3,
        )

        opd_lines = [
            ("1.", "unstack the orange block from on top of the red block"),
            ("2.", "stack the orange block on top of the red block"),
            ("3.", "unstack the blue block from on top of the orange block"),
            ("4.", "stack the blue block on top of the orange block"),
        ]
        for idx, (num, txt) in enumerate(opd_lines):
            ly = 302 - idx * 12.5
            ax.text(334, ly, num, ha="left", va="center", fontsize=5.6, color="#64748b", family="monospace")
            ax.text(349, ly, txt, ha="left", va="center", fontsize=5.6, color="#1e293b", family="monospace")

        draw_rounded_box(ax, 334, 240, 330, 14.5, rx=2.2, facecolor="#fef2f2", edgecolor="#fecaca", lw=0.6, zorder=2)
        ax.text(
            341, 247.2,
            "5\u201343.  ... repeats unstack / stack loop 19\u00d7 until max-token cutoff  \u2717",
            ha="left", va="center", fontsize=5.7, fontweight="bold", color="#b91c1c", zorder=3,
        )

        ax.plot([6, 669], [231, 231], color="#e2e8f0", lw=0.9, zorder=2)

        # =====================================================================
        # PART 2 (MIDDLE): Reference / SeqFull 4-Step Trajectory -> Goal
        # =====================================================================
        ax.text(
            15, 169, "SeqFull\n(Valid)",
            rotation=90, ha="center", va="center",
            fontsize=6.5, fontweight="bold", color="#15803d",
        )

        xs_top = [74, 209, 344, 479, 614]
        y_top = 128.0
        cw = 72.0

        draw_state_card(ax, xs_top[0], y_top, "Init", [(-20, ["R", "O"]), (0, ["B"]), (20, ["Y"])], card_w=cw)
        draw_state_card(ax, xs_top[1], y_top, "State 1", [(-20, ["R", "O"]), (20, ["Y"])], held="B", gripper_dx=0, card_w=cw)
        draw_state_card(ax, xs_top[2], y_top, "State 2", [(-12, ["R", "O", "B"]), (16, ["Y"])], card_w=cw)
        draw_state_card(ax, xs_top[3], y_top, "State 3", [(-12, ["R", "O", "B"])], held="Y", gripper_dx=12, card_w=cw)
        draw_state_card(ax, xs_top[4], y_top, "Goal \u2713", [(0, ["R", "O", "B", "Y"])], status="goal", card_w=cw)

        top_actions = ["pick-up(B)", "stack(B,O)", "pick-up(Y)", "stack(Y,B)"]
        for i, act in enumerate(top_actions):
            x_left = xs_top[i] + cw / 2 + 5.0
            x_right = xs_top[i + 1] - cw / 2 - 5.0
            draw_straight_action(ax, x_left, x_right, y_top + 41.0, act, color="#1e293b")

        # =====================================================================
        # PART 3 (BOTTOM): Pure OPD Trajectory -> Crimson Loop -> Cutoff / Fail
        # =====================================================================
        ax.text(
            15, 51, "Pure OPD\n(Failed)",
            rotation=90, ha="center", va="center",
            fontsize=6.5, fontweight="bold", color="#b91c1c",
        )

        y_bot = 10.0
        y_mid = y_bot + 41.0

        # Init card (x = 74, aligned with top Init)
        draw_state_card(ax, 74, y_bot, "Init", [(-20, ["R", "O"]), (0, ["B"]), (20, ["Y"])], card_w=cw)

        # Crimson Circular Loop between Init (74) and State 1 (344), centered at x = 209 (under top State 1)
        draw_circular_loop(
            ax,
            lcx=209.0,
            lcy=y_mid,
            lrad=33.0,
            top_label="1. unstack(O,R)",
            bot_label="2. stack(O,R)",
            mid_line1="Action Loop",
            mid_line2="(self-undo)",
            mid_line3="\u00d719 repeats",
        )

        # State 1 card (x = 344, aligned under top State 2): unstack(O,R) -> O held, R/B/Y on table
        draw_state_card(
            ax, 344, y_bot, "State 1",
            [(-20, ["R"]), (0, ["B"]), (20, ["Y"])],
            held="O", gripper_dx=-16, card_w=cw,
        )

        # Arrow from State 1 to Terminal Cutoff / Fail card (x = 614, aligned under top Goal)
        draw_straight_action(
            ax, 392.0, 566.0, y_mid,
            "token cutoff",
            color="#b91c1c",
            sublabel="(SOR = 100%)",
        )

        draw_state_card(
            ax, 614, y_bot, "Stuck / Fail \u2717",
            [(-20, ["R", "O"]), (0, ["B"]), (20, ["Y"])],
            status="fail", card_w=cw,
        )

        out_pdf = FIGURES / "opd_planning_collapse.pdf"
        out_png = ARTIFACT_DIR / "opd_planning_collapse_v4.png"
        fig.patch.set_facecolor("white")
        fig.savefig(out_pdf, dpi=300)
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"Saved PDF: {out_pdf}")
        print(f"Saved PNG: {out_png}")


if __name__ == "__main__":
    main()
