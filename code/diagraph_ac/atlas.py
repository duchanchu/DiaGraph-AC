from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from .anatomy import layout
from .protocol import Study
from .records import replacement
from .sweeps import REGIONS, ZONES

INK = "#163851"
GREEN = "#157969"
OCHRE = "#BA601D"
LIME = "#B0D299"
PALE = "#EAF3F6"
COLORS = {
    "clinical": "#787E8A",
    "global": OCHRE,
    "histogram": "#714D83",
    "complete": "#C18418",
    "anatomical": INK,
    "adaptive": GREEN,
}
LABELS = {
    "clinical": "Clinical",
    "global": "Clinical + global",
    "histogram": "Histogram boosting",
    "complete": "No anatomy",
    "anatomical": "Fixed eight",
    "adaptive": "Adaptive",
}


def canvas(title: str, rows: int, cols: int) -> tuple[Figure, list[Axes]]:
    figure = Figure(figsize=(6.2 * cols, 4.2 * rows), layout="constrained")
    figure.suptitle(title, fontsize=16, fontweight="bold", color=INK)
    grid = figure.subplots(rows, cols, squeeze=False)
    axes = list(grid.flat)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=PALE)
    return figure, axes


def save(figure: Figure, destination: Path) -> None:
    with replacement(destination) as file:
        figure.savefig(file, format="png", dpi=180, metadata={"Software": None})
    figure.clear()


def discrimination(data: dict[str, Any], study: Study) -> Figure:
    fig, axes = canvas("Discrimination and utility across sites", 2, 2)
    roc, calibration, benefit, bars = axes
    results = data["performance"]["prospective"]
    for key in ("global", "histogram", "complete", "adaptive"):
        row = results[key]
        points = row["curves"]
        auc = row["auroc"]
        name = LABELS[key]
        text = name if auc is None else f"{name} ({auc:.3f})"
        roc.plot(
            points["false_positive_rate"],
            points["true_positive_rate"],
            label=text,
            color=COLORS[key],
        )
        bins = row["calibration"]["points"]
        calibration.plot(
            [p["predicted"] for p in bins],
            [p["observed"] for p in bins],
            marker="o",
            ms=4,
            label=name,
            color=COLORS[key],
        )
    for ax in (roc, calibration):
        ax.plot([0, 1], [0, 1], ls=":", color=INK, alpha=0.5)
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.legend(fontsize=8, frameon=False)
    roc.set(xlabel="1 − specificity", ylabel="Sensitivity", title="Prospective ROC")
    calibration.set(
        xlabel="Predicted probability", ylabel="Observed proportion", title="Calibration"
    )
    for key in ("adaptive", "anatomical", "histogram", "global"):
        curve = results[key]["curves"]["decision"]
        benefit.plot(curve["threshold"], curve["model"], label=LABELS[key], color=COLORS[key])
    reference = results["adaptive"]["curves"]["decision"]
    for name, style in (("all", "--"), ("none", ":")):
        benefit.plot(
            reference["threshold"], reference[name], style, label=name.title(), color="grey"
        )
    benefit.axvline(study.reported.risk, color=INK, lw=1, ls=":")
    benefit.set(xlabel="Threshold", ylabel="Net benefit", title="Decision curves")
    benefit.legend(frameon=False, fontsize=8, ncol=2)
    sites = list(data["sites"])
    x = np.arange(len(sites))
    for offset, field, color, name in (
        (-0.18, "retrospective_auroc", INK, "Retrospective"),
        (0.18, "auroc", GREEN, "Prospective"),
    ):
        values = [data["sites"][s].get(field) for s in sites]
        heights = [np.nan if v is None else v for v in values]
        bars.bar(x + offset, heights, 0.36, color=color, label=name)
    bars.set_xticks(x, [f"Site {s}" for s in sites])
    bars.set(ylim=(0, 1.1), ylabel="AUROC", title="Full site cohorts")
    bars.legend(ncol=2, frameon=False, fontsize=8)
    return fig


def phenotype_plot(summary: dict[str, Any]) -> Figure:
    fig, axes = canvas("Phase lag and 48-hour reintubation", 1, 2)
    for ax, field, title in zip(
        axes,
        ("quintiles", "preserved_tertiles"),
        ("All prospective encounters", "Mean thickening fraction ≥25%"),
        strict=True,
    ):
        ax.set_title(title)
        if field not in summary:
            ax.set_axis_off()
            continue
        bins = summary[field]["groups"]
        x = np.arange(len(bins))
        heights = [np.nan if p["risk"] is None else p["risk"] * 100 for p in bins]
        names = [f"Q{i+1}" for i in x] if len(x) == 5 else ["Low", "Middle", "High"]
        labels = [f"{name}\n(n={p['n']})" for name, p in zip(names, bins, strict=True)]
        bars = ax.bar(x, heights, color=GREEN, width=0.65)
        ax.bar_label(bars, fmt="%.1f%%", padding=4)
        ax.margins(y=0.18)
        ax.set_xticks(x, labels)
        ax.set(ylabel="Reintubation (%)", xlabel="Bilateral lag group")
    return fig


def operations_plot(data: dict[str, Any]) -> Figure:
    fig, axes = canvas("Historical workflow audit", 2, 2)
    operating, burden, timing, action = axes
    labels = ["Silent", "Visible"]
    ticks = np.arange(2)
    phases = [data["phases"][name.lower()] for name in labels]
    for j, key in enumerate(("alert_rate", "sensitivity", "specificity")):
        values = [item["operating"][key] for item in phases]
        heights = [np.nan if v is None else 100 * v for v in values]
        operating.bar(
            ticks + 0.24 * (j - 1),
            heights,
            0.24,
            label=key.replace("_", " ").title(),
            color=(INK, GREEN, OCHRE)[j],
        )
    operating.set(ylabel="Percent", ylim=(0, 120))
    operating.legend(frameon=False, ncol=3, fontsize=8)
    burden.bar(ticks, [100 * v["escalation"] for v in phases], 0.6, color=GREEN)
    burden.set(ylabel="Escalation (%)", ylim=(0, 100))
    zones = burden.twinx()
    zones.plot(ticks, [v["mean_zones"] for v in phases], marker="o", color=OCHRE)
    zones.set(ylabel="Zones per encounter", ylim=(4, 8))
    for i, phase in enumerate(phases):
        latency = phase["latency_seconds"]
        if latency["available"]:
            median = latency["median"]
            error = [[median - latency["q1"]], [latency["q3"] - median]]
            timing.bar(i, median, width=0.5, yerr=error, color=INK, capsize=5)
            timing.scatter(
                i, latency["p95"], color=OCHRE, label="95th percentile" if i == 0 else None
            )
    timing.set(ylabel="Seconds from final clip")
    if timing.get_legend_handles_labels()[0]:
        timing.legend(frameon=False)
    for ax in (operating, burden, timing):
        ax.set_xticks(ticks, labels)
    response = data["response"]
    counts = [
        response["alerts"],
        response["acknowledged"],
        response["changed"],
        phases[1]["safety"]["missed"],
    ]
    bars = action.bar(
        ["Alerts", "Ack ≤30 min", "Changes", "Missed"], counts, color=[INK, GREEN, LIME, OCHRE]
    )
    action.bar_label(bars, padding=3)
    action.set_ylabel("Visible encounters")
    action.margins(y=0.18)
    return fig


def box(ax: Axes, x: float, y: float, w: float, h: float, label: str, color: str = PALE) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015", ec=INK, fc=color, lw=0.7, zorder=4
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, label, zorder=5, color=INK, ha="center", va="center", fontsize=9)


def arrow(ax: Axes, source: tuple[float, float], target: tuple[float, float]) -> None:
    ax.annotate("", xy=target, xytext=source, arrowprops={"arrowstyle": "->", "color": INK})


def flow_figure(data: dict[str, Any]) -> Figure:
    fig = Figure(figsize=(11, 5), layout="constrained")
    ax = fig.subplots()
    ax.set_axis_off()
    ax.set(xlim=(0, 10), ylim=(0, 5), title="Study phases and inclusion")
    flow = data["flow"]["strata"]
    performance = data["performance"]
    for i, (phase, name) in enumerate(
        (("retrospective", "Retrospective"), ("prospective", "Prospective"))
    ):
        row = flow[phase + "_pooled"]
        y = 3.4 - 2.4 * i
        denominator = f" of {row['eligible']} eligible" if row["eligible"] is not None else ""
        text = f"{name}\n{row['included']} included{denominator}\n{row['events']} events"
        box(ax, 0.15, y, 2.4, 0.98, text, LIME)
        if i == 0:
            splits: tuple[tuple[str, str], ...] = (
                ("development_A", "All A"),
                ("internal", "Validation A"),
                ("external_B", "External B"),
                ("external_C", "External C"),
            )
        else:
            splits = (("silent", "Silent"), ("visible", "Visible"))
        for j, (group, label) in enumerate(splits):
            x = 3.2 + j * 1.7
            stats = performance.get(group, {}).get("adaptive", {})
            box(
                ax,
                x,
                y,
                1.55,
                0.98,
                f"{label}\nn = {stats.get('n',0)}\n{stats.get('events',0)} events",
            )
        arrow(ax, (2.58, y + 0.49), (3.16, y + 0.49))
    ax.text(3.2, 3.1, "Internal validation is a subset of Site A.", color=INK, fontsize=9)
    ax.text(3.2, 0.65, "Evaluation with frozen weights and thresholds.", color=INK, fontsize=9)
    return fig


def graph_figure(study: Study) -> Figure:
    fig = Figure(figsize=(11, 4), layout="constrained")
    ax = fig.subplots()
    ax.set(xlim=(-1, 10.4), ylim=(-1.1, 3.2), title="Regional graph and acquisition budget")
    ax.set_axis_off()
    prior, paired = layout(study.reported, True)
    locations = [(i % 4 * 1.55, 2.0 - 2 * (i // 4)) for i in range(8)]
    for i, j in (prior.triu(1) > 0).nonzero().tolist():
        x, y = locations[i]
        u, v = locations[j]
        if paired[i, j]:
            ax.plot([x, u], [y, v], ls="--", color=GREEN)
        elif abs(i - j) == 1:
            ax.plot([x, u], [y, v], color=INK)
        else:
            bend = 0.2 if y == 0 else -0.2
            ax.annotate(
                "",
                xy=(x, y),
                xytext=(u, v),
                arrowprops={
                    "arrowstyle": "-",
                    "connectionstyle": f"arc3,rad={bend}",
                    "color": "grey",
                    "lw": 0.6,
                },
            )
    for i, (side, zone) in enumerate(REGIONS):
        x, y = locations[i]
        color = LIME if zone in ZONES[:2] else PALE
        box(ax, x - 0.63, y - 0.24, 1.26, 0.48, side + " " + zone, color)
    box(ax, 6.1, 1.73, 3.6, 0.6, "Initial bilateral anterior + lateral", LIME)
    label = f"Entropy ≥ {study.reported.entropy:g} nats"
    box(ax, 6.1, 0.68, 3.6, 0.6, label)
    box(ax, 6.1, -0.37, 3.6, 0.6, "Add posterior and apposition")
    for y in (1.7, 0.65):
        arrow(ax, (7.9, y), (7.9, y - 0.39))
    ax.text(0, -0.9, "Dashed links carry the bilateral phase lag.", color=GREEN)
    return fig


def render(data: dict[str, Any], study: Study, folder: Path) -> None:
    save(flow_figure(data), folder / "accrual.png")
    save(graph_figure(study), folder / "bilateral.png")
    if "prospective" in data["performance"]:
        save(discrimination(data, study), folder / "performance.png")
        save(phenotype_plot(data["lag_analysis"]["prospective"]), folder / "lag.png")
    if "workflow" in data and all(g["scored"] for g in data["workflow"]["phases"].values()):
        save(operations_plot(data["workflow"]), folder / "workflow.png")
