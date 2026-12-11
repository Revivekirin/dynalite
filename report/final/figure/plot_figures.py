"""Render DynaLite's paper figures from the audited ALOHA and RoboCasa results."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from method_figure import draw_method


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "plots"
RED, BLUE, GREEN = "#d93835", "#377eba", "#3a8f6b"
INK, GRAY, LIGHT, GRID = "#222222", "#535d68", "#9aa5b1", "#dde2e7"
PALE_BLUE, PALE_RED = "#eaf1f8", "#faeded"

# Match the printed width so sizes below remain in points in the ACL PDF.
COLUMN_WIDTH = 3.03
PANEL_WIDTH = .49 * COLUMN_WIDTH
COLUMN_STYLE = {
    "axes.labelsize": 8.6, "axes.labelweight": "normal", "axes.labelpad": 2.1,
    "xtick.labelsize": 8.1, "ytick.labelsize": 8.1, "legend.fontsize": 7.8,
    "axes.linewidth": .82, "grid.linewidth": .50, "grid.color": "#d6dce1",
    "xtick.major.width": .78, "ytick.major.width": .78,
    "lines.linewidth": 1.18, "lines.markersize": 4.0, "lines.markeredgewidth": .86,
}


def load(path):
    return json.loads(Path(path).read_text())


def configure():
    # STIXGeneral is distributed with Matplotlib and is available on headless servers.
    for path in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(path)
    face = "Times New Roman" if "Times New Roman" in font_manager.get_font_names() else "STIXGeneral"
    plt.rcParams.update({
        "font.family": face, "font.size": 8.5, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": .60, "grid.linewidth": .45, "grid.color": GRID,
        "lines.linewidth": 1.20, "lines.markersize": 4, "xtick.major.width": .60,
        "ytick.major.width": .60, "xtick.major.size": 2.7, "ytick.major.size": 2.7,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "mathtext.fontset": "custom", "mathtext.rm": face,
        "mathtext.it": f"{face}:italic", "mathtext.bf": f"{face}:bold",
        "mathtext.cal": f"{face}:italic", "mathtext.bfit": f"{face}:bold:italic",
        "mathtext.sf": face, "mathtext.tt": face,
        "mathtext.fallback": None,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 350,
        "axes.labelcolor": INK, "text.color": INK,
    })


def clean(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(axis="both", pad=2.7)
    ax.grid(axis=grid_axis)


def save(fig, name, *, column=False):
    for ext in ("pdf", "png"):
        fig.savefig(OUTPUT / f"{name}.{ext}", facecolor="white",
                    bbox_inches=None if column else "tight", pad_inches=.035)
    plt.close(fig)


def call_label(name, calls):
    return f"{name}\n({calls} calls)"


def intro_cost(intro):
    modes = ("screen", "lane4_base", "full")
    labels = [call_label(label, intro["budgets"][mode])
              for label, mode in zip(("Immediate", "Naive", "Full"), modes)]
    rows = intro["rows"]
    times = np.array([[r["modes"][m]["seconds"] for m in modes] for r in rows])
    gaps = 1e4 * np.array([[r["modes"][m]["ref_regret"] for m in modes] for r in rows])
    tasks = np.array([r["task"] for r in rows])
    groups = [np.flatnonzero(tasks == t) for t in np.unique(tasks)]
    rng = np.random.default_rng(261210)
    draws = np.concatenate([rng.choice(g, (8000, len(g))) for g in groups], axis=1)
    lo, hi = np.quantile(gaps[draws].mean(axis=1), [.025, .975], axis=0)
    p50 = np.median(times, axis=0)
    speedup = p50[modes.index("lane4_base")] / p50
    latency, left = plt.subplots(figsize=(PANEL_WIDTH, 1.37))
    reference, right = plt.subplots(figsize=(PANEL_WIDTH, 1.37))
    latency.subplots_adjust(left=.39, right=.95, bottom=.29, top=.95)
    reference.subplots_adjust(left=.055, right=.96, bottom=.29, top=.95)
    for ax in (left, right):
        clean(ax, "x")
        ax.set_ylim(2.56, -.56)
        ax.set_yticks(range(3))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    left.set_yticklabels(labels)
    right.tick_params(labelleft=False)
    left.axvline(1, color=GRAY, linestyle=":", linewidth=.85)
    for i, color in enumerate(("#73808b", GRAY, BLUE)):
        left.hlines(i, 1, speedup[i], color=color, alpha=.65, linewidth=.92)
        left.plot(speedup[i], i, "o", color=color, ms=3.4)
        right.hlines(i, lo[i], hi[i], color=color, linewidth=1.3)
        right.plot(gaps.mean(axis=0)[i], i, "o", color=color, ms=4.0)
    left.set(xlim=(.20, 2.04), xticks=(.5, 1, 1.5, 2), xlabel="Speedup (×)")
    right.set(xlim=(0, 3.6), xticks=range(4), xlabel=r"Score gap ($\times 10^{-4}$)")
    save(latency, "fig01a-reranking-speedup", column=True)
    save(reference, "fig01b-reference-gap", column=True)


def rank_repeatability(intro):
    rows = intro["rows"]
    scores = np.asarray([r["scores"] for r in rows])
    positions = np.array([[[1 + (s > v).sum() + .5 * ((s == v).sum() - 1) for v in s] for s in pair]
                          for pair in scores])
    changes = np.abs(positions[:, 0] - positions[:, 1]).mean(axis=1)
    example = min((i for i, (a, b) in enumerate(scores) if len(set(a)) == len(set(b)) == 8),
                  key=lambda i: (abs(changes[i] - np.median(changes)), rows[i]["index"]))
    distribution, left = plt.subplots(figsize=(PANEL_WIDTH, 1.48))
    redraw, right = plt.subplots(figsize=(PANEL_WIDTH, 1.48))
    distribution.subplots_adjust(left=.30, right=.95, bottom=.32, top=.96)
    redraw.subplots_adjust(left=.23, right=.96, bottom=.32, top=.96)
    med = np.median(changes)
    left.ecdf(changes, color=BLUE)
    left.axvline(med, color=GRAY, linestyle="--", linewidth=.85)
    left.set(xlim=(0, 4.15), ylim=(0, 1.03), xticks=range(5), yticks=(0, .5, 1),
             xlabel="Mean absolute\nrank change", ylabel="Cumulative fraction")
    clean(left)
    a, b = positions[example]
    for i in sorted(range(8), key=lambda i: min(a[i], b[i]) == 1):
        winner = min(a[i], b[i]) == 1
        color = BLUE if a[i] == 1 else RED if b[i] == 1 else "#78838c"
        right.plot([0, 1], [a[i], b[i]], color=color, linewidth=1.22 if winner else .77,
                   marker="o", ms=2.9 if winner else 2.5)
        for x, y, align in ((-.09, a[i], "right"), (1.09, b[i], "left")):
            right.text(x, y, f"A{i+1}", ha=align, va="center", color=color if winner else GRAY,
                       fontsize=7.5, fontweight="bold" if winner else "normal")
    right.set(xlim=(-.40, 1.34), ylim=(8.52, .48), xticks=[0, 1], yticks=range(1, 9),
              xticklabels=["Redraw 1", "Redraw 2"], ylabel="Rank")
    right.tick_params(axis="x", length=0)
    right.spines["bottom"].set_visible(False)
    right.spines["left"].set_color(GRAY)
    save(distribution, "fig02a-rank-change", column=True)
    save(redraw, "fig02b-rank-redraw", column=True)


def aloha_results(aloha):
    frontier = aloha["selection"]["frontier"]
    schedule = aloha["evaluation_results"]["schedules"]
    timing = aloha["timing_results"]
    tradeoff, left = plt.subplots(figsize=(PANEL_WIDTH, 1.49))
    sweep, right = plt.subplots(figsize=(PANEL_WIDTH, 1.49))
    tradeoff.subplots_adjust(left=.26, right=.96, bottom=.23, top=.84)
    sweep.subplots_adjust(left=.14, right=.95, bottom=.23, top=.84)
    for ax in (left, right):
        clean(ax)
        ax.set(ylim=(-.5, 19.4), yticks=[0, 5, 10, 15])
    reference = aloha["timing156"]["profile"]
    specs = [
        ("both", "136", GRAY, "v", (-1, 4)),
        (frontier["144"], "144", GREEN, "s", (-2, -9)),
        ("future_only", "F160", BLUE, "^", (-3, 1)),
        ("value_only", "V160", RED, "o", (-1, 7)),
        (reference, "156", GREEN, "D", (4, 2)),
        ("naive", "184", GRAY, "o", (2, 4)),
    ]
    for mode, label, color, marker, offset in specs:
        if mode == reference:
            followup = aloha["timing156"]["modes"]
            speedup = followup["naive"]["p50"] / followup[mode]["p50"]
        else:
            speedup = timing["naive"]["p50_seconds"] / timing[mode]["p50_seconds"]
        e = 100 * schedule[mode]["exceedance"]
        left.plot(speedup, e, marker=marker, color=color, ms=4.0, clip_on=False)
        left.annotate(label, (speedup, e), xytext=offset, textcoords="offset points", fontsize=7.5,
                      fontweight="bold", color=color,
                      ha="right" if offset[0] < 0 else "left")
    left.set(xlim=(.98, 1.33), xticks=[1, 1.1, 1.2, 1.3], xlabel="Speedup (×)",
             ylabel="Path exceedance (%)")
    save(tradeoff, "fig04a-aloha-speedup", column=True)
    x = [int(k) for k in frontier]
    cal = [100 * aloha["calibration_results"][k]["exceedance"] for k in frontier.values()]
    ev = [100 * schedule[k]["exceedance"] for k in frontier.values()]
    right.axhline(10, linewidth=.87, color=GRAY, linestyle=":")
    right.plot(x, cal, color=BLUE, linestyle="--", marker="o", ms=2.35, lw=1.02, label="Calib.")
    right.plot(x, ev, color=RED, marker="o", ms=2.6, label="Eval.")
    right.plot(144, ev[x.index(144)], "s", color=RED, ms=4.1, mfc="white", mew=.9)
    right.plot(156, ev[x.index(156)], "D", color=GREEN, ms=3.9, mfc="white", mew=.9)
    sweep.legend(*right.get_legend_handles_labels(), loc="upper center", ncol=2, handlelength=1.4,
                 handletextpad=.3, columnspacing=.7, borderpad=0, bbox_to_anchor=(.54,1.02))
    right.set(xlim=(132,189), xticks=[136, 156, 184], xlabel="Calls per decision")
    save(sweep, "fig04b-aloha-budget", column=True)


def robocasa_results(rob):
    modes = rob["modes"]
    tradeoff, left = plt.subplots(figsize=(PANEL_WIDTH, 1.47))
    tradeoff.subplots_adjust(left=.30, right=.96, bottom=.23, top=.94)
    clean(left)
    schedules = [
        ("naive", GRAY, "o", (0, -9)),
        ("immediate", INK, "x", (-4, -7)),
        ("future", BLUE, "^", (0, 4)),
        ("value", RED, "o", (1, 4)),
        ("joint", GREEN, "D", (4, -3)),
    ]
    for key, color, marker, offset in schedules:
        row = modes[key]
        point = row["speedup"], 100 * row["success"] / row["n"]
        left.plot(*point, marker=marker, color=color, ms=3.9)
        left.annotate(str(row["calls"]), point, xytext=offset, textcoords="offset points",
                      fontsize=7.5, color=color, ha="right" if offset[0] < 0 else "left")
    left.set(xlim=(.9, 2.33), ylim=(59.95, 62.7), xticks=(1, 1.5, 2), yticks=(60, 61, 62),
             xlabel="Speedup (×)", ylabel="Task success (%)")
    save(tradeoff, "fig05a-robocasa-speedup", column=True)

    per_task, right = plt.subplots(figsize=(PANEL_WIDTH, 1.47))
    per_task.subplots_adjust(left=.49, right=.96, bottom=.23, top=.94)
    clean(right, "x")
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", length=0, pad=2, labelsize=7.7)
    right.axvline(0, color=GRAY, lw=.75)
    labels = {"CoffeeSetupMug": "Mug setup", "PnPCounterToMicrowave": "To microwave", "TurnOnStove": "Stove on"}
    paired = {task: counts["value"] for task, counts in rob["paired_by_task"].items()}
    changed = sorted((task for task, counts in paired.items() if sum(counts.values())),
                     key=lambda t: -paired[t]["gain"])
    for y, task in enumerate(changed):
        gain, loss = paired[task]["gain"], paired[task]["loss"]
        right.barh(y, gain, height=.28, color=GREEN, zorder=3)
        right.barh(y, -loss, height=.28, color=RED, zorder=3)
    right.plot(0, len(changed), ".", color=GRAY, ms=4.5)
    task_labels = [labels.get(t, t) for t in changed] + [f"Other {len(paired) - len(changed)} tasks"]
    right.set(ylim=(len(changed)+.6, -.6), xlim=(-2.6, 5.6), yticks=range(len(task_labels)),
              yticklabels=task_labels, xticks=(-2, 0, 2, 5), xlabel="Starts")
    save(per_task, "fig05b-robocasa-tasks", column=True)


def fixed_budget(aloha, rob):
    ae = aloha["evaluation_results"]["schedules"]
    rob = rob["ablation_original"]
    r = rob["modes"]
    replay, left = plt.subplots(figsize=(PANEL_WIDTH, 1.09))
    rollout, right = plt.subplots(figsize=(PANEL_WIDTH, 1.09))
    replay.subplots_adjust(left=.39, right=.95, bottom=.36, top=.93)
    rollout.subplots_adjust(left=.065, right=.96, bottom=.36, top=.93)
    for ax in (left,right):
        clean(ax,"x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
    for y, (first, second) in enumerate([(ae["future_only"]["exceedance"],ae["value_only"]["exceedance"]),
                                        (r["future120"]["offline"]["exceedance"],r["value"]["offline"]["exceedance"])]):
        left.hlines(y,second*100,first*100,color="#87929a",linewidth=1.1)
        left.plot(first*100,y,"^",color=BLUE,ms=4.4)
        left.plot(second*100,y,"o",color=RED,ms=4.1)
    left.set(ylim=(1.56,-.56),xlim=(-.2,20.3),yticks=(0,1),xticks=(0,10,20))
    left.set_yticklabels([call_label("ALOHA", ae["value_only"]["nfe"]),
                          call_label("RoboCasa", r["value"]["calls"])])
    left.set_xlabel("Above tolerance (%)", fontweight="normal")
    handles=[Line2D([],[],marker="^",linestyle="none",color=BLUE,label="Future-only"),
             Line2D([],[],marker="o",linestyle="none",color=RED,label="Value-only")]
    legend = plt.figure(figsize=(1.80, .19))
    legend.legend(handles=handles, loc="center", ncol=2, handlelength=1,
                  handletextpad=.3, columnspacing=1.2, borderpad=0)
    save(legend, "fig06-legend", column=True)
    d=rob["matched"]
    pp=(d["value_only_success"]-d["future_only_success"])*100/sum(d.values())
    lo,hi=rob["matched_ci_pp"]
    right.axvline(0,color=GRAY,lw=.89,linestyle=":")
    right.errorbar(pp,0,xerr=[[pp-lo],[hi-pp]],fmt="o",ms=4.2,color=INK,
                   elinewidth=1.3,capsize=2.45,capthick=1.0)
    right.set(ylim=(-.7,.7),xlim=(-3,5),yticks=[],xticks=(-2,0,2,4))
    right.set_xlabel("Success gap (pp)", fontweight="normal")
    save(replay, "fig06a-budget-motion", column=True)
    save(rollout, "fig06b-budget-success", column=True)


def disagreement(aloha):
    cases=aloha["disagreement"]["cases"]
    fig,ax=plt.subplots(figsize=(COLUMN_WIDTH,1.98))
    fig.subplots_adjust(left=.16,right=.98,bottom=.21,top=.79)
    clean(ax)
    for outcome,color,marker,label in [("01",RED,"o","Value-only\n120 calls"),
                                        ("10",BLUE,"^","Fixed joint\n96 calls")]:
        selected=[d for d in cases if d["outcome"]==outcome]
        ax.scatter([1e4*d["screen_margin"] for d in selected],[d["path_gap_mm"] for d in selected],
                   color=color,marker=marker,s=20.25,edgecolor="white",linewidth=.5,label=label,zorder=3)
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,.995),ncol=2,
               handlelength=1,handletextpad=.28,columnspacing=.85,borderpad=0)
    ax.set(xlim=(-.05,2.31),ylim=(.35,3.2),xlabel=r"First-pass score margin ($\times 10^{-4}$)",
           ylabel="Mean wrist-path gap (mm)",xticks=(0,.5,1,1.5,2),yticks=(.5,1,1.5,2,2.5,3))
    save(fig,"figs01-first-disagreement",column=True)


def main():
    configure()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    intro=load(ROOT/"data/intro_data.json")
    aloha=load(ROOT/"data/aloha_paper_data.json")
    rob=load(ROOT/"data/robocasa_paper_data.json")
    for mode, stats in rob["modes"].items():
        if stats["success"] != sum(task[mode] for task in rob["by_task"].values()):
            raise ValueError(f"Per-task counts do not sum to the reported successes for {mode}")

    plots = {
        "method": (draw_method, ()),
        "cost": (intro_cost, (intro,)), "ranks": (rank_repeatability, (intro,)),
        "aloha": (aloha_results, (aloha,)), "robocasa": (robocasa_results, (rob,)),
        "budget": (fixed_budget, (aloha, rob)), "disagreement": (disagreement, (aloha,)),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=plots, help="Regenerate a single figure.")
    selected = parser.parse_args().only
    for key, (draw, args) in plots.items():
        if selected is None or key == selected:
            style = COLUMN_STYLE if key in {"cost", "ranks", "aloha", "robocasa", "budget", "disagreement"} else {}
            with plt.rc_context(style):
                draw(*args)


if __name__=="__main__":
    main()
