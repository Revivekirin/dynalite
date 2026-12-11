"""Cosmos reranking as a nested evaluator; a RoboCasa decision connects replay to closed-loop evaluation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "plots"
STEM = "fig03-replay-schedule-search"

W, H = 486, 244
INK, MUTED, GREY = "#203343", "#485d66", "#789096"
FUTURE, VALUE, TEAL = "#205689", "#934827", "#14665f"


def label(ax, x, y, string, size=9, color=INK, *, bold=False, align="left", italic=False):
    return ax.text(x, y, string, ha=align, va="center", fontsize=size, color=color,
                   fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal",
                   clip_on=False, zorder=8)


def box(ax, x, y, w, h, fill, edge="none", radius=0, weight=.7):
    patch = FancyBboxPatch((x,y), w,h,boxstyle=f"round,pad=0,rounding_size={radius}",
                           facecolor=fill, edgecolor=edge, linewidth=weight)
    ax.add_patch(patch)
    return patch


def stroke(ax, points, color=MUTED, weight=.8, style="-", z=2):
    x, y = zip(*points)
    return ax.plot(x, y, color=color, lw=weight, linestyle=style, solid_capstyle="round",
                   zorder=z)[0]


def arrow(ax, start, end, color=MUTED, size=6.5):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=size,
                                color=color, lw=.85, shrinkA=0, shrinkB=0, zorder=4))


def dot(ax, x, y, r, fill, edge, weight=.75):
    patch = Circle((x,y), r, facecolor=fill, edgecolor=edge, lw=weight, zorder=5)
    ax.add_patch(patch)


def record(ax, scene):
    box(ax, 1, 1, 100, 132, "#f6f3ee", "#d7d2c9", radius=4)
    label(ax, 8, 11, "Record once", 12.5, bold=True)
    label(ax, 8, 24, "RoboCasa · microwave", 9.4, MUTED)
    frame = plt.imread(DATA / "method-robocasa-observation.png")
    width = frame.shape[1]
    height = round(width * 43 / 84)
    # The upper part of the side-camera view contains the arm and control panel.
    top = round(.10 * frame.shape[0])
    ax.imshow(frame[top:top + height], extent=(8, 92, 74, 31),
              aspect="auto", interpolation="lanczos", zorder=2)
    label(ax, 8, 82, "8 action proposals", 9.8, bold=True)
    finalists = set(scene["finalists"])
    for gpu in range(4):
        x = 8 + 22 * gpu
        for row, candidate in enumerate((gpu, gpu + 4)):
            y = 95 + 13 * row
            kept = candidate in finalists
            box(ax, x, y - 5.7, 18, 11.4, INK if kept else "white",
                INK if kept else "#b9beba", radius=1.8, weight=.6)
            label(ax, x + 9, y, f"A{candidate + 1}", 9.1,
                  "white" if kept else MUTED, bold=kept, align="center")
    box(ax, 8, 120, 6, 6, INK, radius=1)
    label(ax, 17, 123, "Finalist per GPU", 9.3, MUTED)
    stroke(ax, [(94, 101.5), (107, 101.5), (107, 31)], MUTED, .72)
    arrow(ax, (107, 31), (211, 31), MUTED)


def rail(ax, x, y, span, reference, selected, color):
    native = np.linspace(0, 10, reference["count"])
    if selected["kind"] == "native":
        places = native
    elif selected["kind"] == "first":
        places = [0]
    else:
        places = selected["grid"]
    assert len(places) == selected["count"]
    stroke(ax, [(x, y), (x + span, y)], "#9aadb4", .65)
    for pos in native:
        dot(ax, x + pos * span / 10, y, 2.8, "white", "#6f828b", .65)
    for pos in places:
        dot(ax, x + pos * span / 10, y, 1.9, color, color, .4)


def replay(ax, scene):
    box(ax, 115, 1, 370, 132, "#f4f6f7", "#c9d4d7", radius=4)
    label(ax, 124, 12, "Replay the Cosmos reranker", 12.5, bold=True)
    centers = (168, 246, 324)
    label(ax, 246, 31, "Each finalist", 10.2, bold=True, align="center")
    stroke(ax, [(246, 37), (246, 40), (168, 40), (168, 45)], MUTED)
    stroke(ax, [(246, 40), (324, 40), (324, 45)], MUTED)
    stroke(ax, [(246, 40), (246, 45)], MUTED)
    for branch, cx in enumerate(centers):
        box(ax, cx - 31, 46, 62, 24, "#e4eef6", "#a7bfd1", radius=3)
        label(ax, cx, 53, f"Future {branch + 1}", 10.2, FUTURE, bold=True, align="center")
        rail(ax, cx - 20, 63, 40, scene["naive_schedule"]["future"][branch],
             scene["schedule"]["future"][branch], FUTURE)
        # Two fixed value draws and one adjustable value schedule per future.
        x1, x2, x3 = cx - 20, cx - 5, cx + 15
        stroke(ax, [(cx, 70), (cx, 75), (x1, 75), (x1, 79)], MUTED, .7)
        stroke(ax, [(cx, 75), (x3, 75), (x3, 79)], MUTED, .7)
        stroke(ax, [(x2, 75), (x2, 79)], MUTED, .7)
        for x in (x1, x2):
            dot(ax, x, 85, 5.3, "#e0e5e6", "#95a3a9", .55)
            dot(ax, x, 85, 1.7, "#5f717b", "#5f717b", .3)
        box(ax, x3 - 11, 79.5, 22, 11, "#fff0e7", "#d4a98f", radius=3)
        rail(ax, x3 - 7, 85, 14, scene["naive_schedule"]["value"][branch],
             scene["schedule"]["value"][branch], VALUE)
        for x in (x1, x2, x3):
            stroke(ax, [(x, 91), (x, 94.5)], MUTED, .65)
        stroke(ax, [(x1, 94.5), (x3, 94.5)], MUTED, .65)
        stroke(ax, [(cx, 94.5), (cx, 100)], MUTED, .65)
    stroke(ax, [(168, 100), (324, 100)], MUTED)
    arrow(ax, (324, 100), (365, 100), MUTED)
    label(ax, 418, 67, "3 value draws", 10.2, VALUE, bold=True, align="center")
    label(ax, 418, 79, "per future", 9.5, VALUE, align="center")
    box(ax, 366, 92, 103, 17, "white", "#b6c5c9", radius=2)
    label(ax, 417.5, 100.5, "Majority mean", 10.2, bold=True, align="center")
    stroke(ax, [(125, 115), (475, 115)], "#ccd6d9", .6)
    for x, color, name in ((130, None, "Naive call"), (201, FUTURE, "Joint future"), (285, VALUE, "Joint value")):
        dot(ax, x, 124, 2.7, color or "white", color or "#768893", .7)
        label(ax, x + 7, 124, name, 9.1, color or MUTED)
    label(ax, 469, 124, "Top candidate", 10.2, align="right", bold=True)


def motion(ax, scene):
    keys = (scene["naive_winner"], scene["joint_winner"])
    # Front projection (y–z) with common origin and scale; reported gaps use full 3-D paths.
    traces = [np.asarray(scene["gripper_xyz_mm"][str(k)])[:, 1:] for k in keys]
    points = np.concatenate(traces)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    scale = min(52 / np.ptp(points[:, 0]), 44 / np.ptp(points[:, 1]))
    for i in (1, 0):
        yz = (traces[i] - center) * scale
        stroke(ax, list(zip(37 + yz[:, 0], 192 - yz[:, 1])),
               (MUTED, TEAL)[i], (1.05, 1.45)[i], ("--", "-")[i])
    label(ax, 8, 227, "Gripper path (y–z)", 9.1, MUTED)
    for y, kind, color, k in ((173, "Naive", MUTED, keys[0]), (187, "Joint", TEAL, keys[1])):
        stroke(ax, [(79, y), (92, y)], color, 1.2, "--" if kind == "Naive" else "-")
        label(ax, 97, y, f"{kind}  A{k + 1}", 9.6, color)
    label(ax, 80, 208, f'{scene["scene_distance_mm"]:.2f} mm gap', 11.6, bold=True)
    label(ax, 80, 222, f'{scene["scene_tolerance_mm"]:.2f} mm tolerance', 9.3, MUTED)


def select(ax, scene, rollout):
    box(ax, 1, 143, 484, 99, "#edf5f1", "#bdd3c9", radius=4)
    motion_entry_x = 80
    stroke(ax, [(419, 133), (419, 138), (motion_entry_x, 138)], TEAL, .75)
    arrow(ax, (motion_entry_x, 138), (motion_entry_x, 144), TEAL)
    label(ax, 8, 155, "Compare winning motions", 12, bold=True)
    label(ax, 173, 155, "Select a schedule", 12, bold=True)
    stroke(ax, [(164, 150), (164, 235)], "#bfd1c8", .72)
    stroke(ax, [(333, 150), (333, 235)], "#bfd1c8", .72)
    motion(ax, scene)

    budgets, counts = np.asarray(scene["frontier"]).T
    rates = 100 * counts / scene["n_calibration"]
    xs = 188 + 129 * (budgets - budgets.min()) / np.ptp(budgets)
    ys = 216 - 1.65 * rates
    label(ax, 173, 170, "Scenes outside tolerance", 9.6, MUTED)
    for rate in (0, 10):
        y = 216 - 1.65 * rate
        stroke(ax, [(186, y), (319, y)], "#92aca0", .7, "--" if rate else "-")
    label(ax, 185, 216, "0%", 8.2, MUTED, align="right")
    label(ax, 318, 194, "10% cutoff", 8.6, MUTED, align="right")
    stroke(ax, list(zip(xs, ys)), TEAL, 1.2)
    for budget, x, y in zip(budgets, xs, ys):
        is_choice = budget == scene["nfe"]
        dot(ax, x, y, 3.7 if is_choice else 1.9, TEAL if is_choice else "#edf5f1",
            "white" if is_choice else TEAL, .9)
        if budget in (budgets.min(), scene["nfe"], budgets.max()):
            label(ax, x, 224, str(budget), 8.9, TEAL if is_choice else MUTED,
                  bold=is_choice, align="center")
    label(ax, 251, 236, "Calls per decision", 9.1, MUTED, align="center")

    label(ax, 345, 155, "Naive → Joint", 12, bold=True)
    label(ax, 345, 172, "Denoiser calls", 9.6, MUTED)
    label(ax, 345, 187, f'{scene["naive_nfe"]} → {scene["nfe"]}', 17, TEAL, bold=True)
    label(ax, 345, 208, "Closed-loop success", 9.6, MUTED)
    rates = [100 * rollout[k]["success"] / rollout[k]["n"] for k in ("naive", "joint")]
    label(ax, 345, 223, f"{rates[0]:.1f}% → {rates[1]:.1f}%", 14, INK, bold=True)


def draw_method():
    scene=json.loads((DATA/"method-robocasa.json").read_text())
    rollout = json.loads((DATA / "robocasa_paper_data.json").read_text())["modes"]
    assert (rollout["naive"]["calls"], rollout["joint"]["calls"]) == (scene["naive_nfe"], scene["nfe"])
    for path in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(path)
    font="Times New Roman" if "Times New Roman" in font_manager.get_font_names() else "STIXGeneral"
    with plt.rc_context({"font.family":[font,"DejaVu Serif"], "svg.fonttype":"none", "svg.hashsalt":STEM,
                         "pdf.fonttype":42, "ps.fonttype":42}):
        fig,ax=plt.subplots(figsize=(W/72,H/72))
        fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
        ax.set(xlim=(0,W),ylim=(H,0),aspect="auto")
        ax.axis("off")
        record(ax, scene)
        replay(ax, scene)
        select(ax, scene, rollout)
        OUTPUT.mkdir(parents=True,exist_ok=True)
        for ext in ("svg","pdf","png"):
            fig.savefig(OUTPUT/f"{STEM}.{ext}",dpi=280,facecolor="white")
        plt.close(fig)


if __name__=="__main__":
    draw_method()
