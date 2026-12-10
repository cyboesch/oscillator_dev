#!/usr/bin/env python3
"""Figure of the five hidden-unit architectures in use on 2026-12-10 (drawn, no data).

Every panel shows the same three layers: one global unit with K states, one patch unit per patch position, and the
pixels. The panels differ in which couplings exist:
 1. locked model            global unit -> pixels; patch units -> pixels; no coupling between hidden units
 2. tree                    as 1, plus a learned table J between the global unit and every patch unit
 3. tree, layered           as 2, but the global unit has no pixel couplings (train_tree.py --tree-top-only)
 4. templates per state     as 2, but every patch unit holds one block of templates per global state and J is a fixed
                            block pattern (--tree-block N)
 5. templates per state,    4 without pixel couplings of the global unit (--tree-block N --tree-top-only)
    layered
Writes figures/architecture_variants_2026-12-10.png (and .svg; *.png is ignored by git, the .svg is not).
Usage (CPU job, from this folder):  sbatch jobs/run_cpu.sh make_architecture_figure.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, FILL, PAPER = "#17232b", "#5a6b76", "#e3e9ec", "#ffffff"
ACC = "#b4530a"                                   # the coupling between hidden units
OFF = "#c3ccd1"

PANELS = [
    ("1  Locked model", "no coupling between\nhidden units", dict(pix=True, J=None, blocks=False)),
    ("2  Tree", "J learned: the global state sets\nthe odds of each template", dict(pix=True, J="learned", blocks=False)),
    ("3  Tree, layered", "as 2, global unit without\npixel couplings", dict(pix=False, J="learned", blocks=False)),
    ("4  Templates per global state", "J fixed: each global state\nswitches on its own block", dict(pix=True, J="fixed", blocks=True)),
    ("5  Templates per global state,\n   layered", "as 4, global unit without\npixel couplings", dict(pix=False, J="fixed", blocks=True)),
]


def box(ax, x, y, w, h, fc=FILL, ec=INK, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4", fc=fc, ec=ec, lw=lw, zorder=3))


def draw(ax, title, note, pix, J, blocks):
    ax.set_xlim(0, 360)
    ax.set_ylim(268, -34)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(4, -14, title, fontsize=10.5, fontweight="bold", color=INK, va="center", ha="left")
    # global unit with 4 state cells (the second is the current state where that matters)
    box(ax, 118, 18, 124, 40)
    ax.text(180, 30, "global unit, K states", fontsize=7.6, color=INK, ha="center", va="center", zorder=4)
    for i in range(4):
        on = blocks and i == 1
        ax.add_patch(Rectangle((126 + 28 * i, 40), 24, 12, fc=ACC if on else PAPER, ec=ACC if on else INK, lw=0.9, zorder=4))
    # coupling between the global unit and the patch units
    if J:
        for x0, x1 in ((160, 70), (180, 180), (200, 290)):
            ax.plot([x0, x1], [58, 108], color=ACC, lw=2.2, ls="-" if J == "learned" else (0, (5, 2.2)), zorder=2,
                    solid_capstyle="round")
        ax.text(258, 66, "J, learned" if J == "learned" else "J, fixed gate", fontsize=8, color=ACC, ha="left",
                va="center", fontweight="bold")
    # patch units
    for cx in (70, 180, 290):
        box(ax, cx - 40, 108, 80, 42)
        ax.text(cx, 119, "patch unit", fontsize=7.6, color=INK, ha="center", va="center", zorder=4)
        if blocks:                                 # one block of templates per global state
            for i in range(4):
                on = i == 1
                ax.add_patch(Rectangle((cx - 35 + 18 * i, 129), 15, 14, fc=ACC if on else PAPER, ec=ACC if on else OFF,
                                       lw=0.9, zorder=4))
        else:                                      # one dictionary for all global states
            ax.add_patch(Rectangle((cx - 35, 129), 69, 14, fc=PAPER, ec=INK, lw=0.9, zorder=4))
            for i in range(1, 8):
                ax.plot([cx - 35 + 69 * i / 8] * 2, [129, 143], color=MUTED, lw=0.5, zorder=5)
    # patch units -> pixels (templates)
    for cx, xs in ((70, (44, 64, 84, 104)), (180, (144, 164, 184, 204)), (290, (244, 264, 284, 304))):
        for k, xp in enumerate(xs):
            ax.plot([cx - 18 + 12 * k, xp + 8], [150, 200], color=INK, lw=0.9, zorder=1)
    # global unit -> pixels
    if pix:
        ax.plot([131, 125], [58, 200], color=MUTED, lw=0.9, zorder=1)
        ax.text(100, 84, "W, Q", fontsize=8, color=MUTED, ha="right", va="center")
    else:
        ax.text(100, 84, "no W, Q", fontsize=8, color=MUTED, ha="right", va="center", style="italic")
    # pixels
    for i in range(14):
        ax.add_patch(Rectangle((36 + 20 * i, 200), 16, 16, fc=PAPER, ec=INK, lw=0.9, zorder=3))
    ax.text(180, 230, "pixels", fontsize=8, color=MUTED, ha="center", va="center")
    ax.text(180, 254, note, fontsize=8.2, color=MUTED, ha="center", va="center", linespacing=1.25)


def main():
    fig, axes = plt.subplots(1, 5, figsize=(19.5, 3.95), facecolor=PAPER)
    for ax, (title, note, kw) in zip(axes, PANELS):
        draw(ax, title, note, **kw)
    fig.text(0.012, 0.035,
             "Thin lines: couplings to the pixels (templates).  Orange: coupling J between the global unit and a patch unit "
             "(solid: learned; dashed: fixed block pattern).  Patch unit bar: one dictionary for all global states (2, 3) or "
             "one block per global state, filled = the block of the current global state (4, 5).",
             fontsize=8.6, color=MUTED, ha="left", va="center")
    fig.subplots_adjust(left=0.008, right=0.992, top=0.99, bottom=0.09, wspace=0.04)
    out = os.path.join(HERE, "figures")
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "svg"):
        f = os.path.join(out, f"architecture_variants_2026-12-10.{ext}")
        fig.savefig(f, dpi=220, facecolor=PAPER)
        print("wrote", f, flush=True)


if __name__ == "__main__":
    main()
