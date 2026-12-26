"""Static figures. Missing measurements are left blank and labelled, never drawn as zero."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID, AXIS, EMPTY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
# Color and marker belong to the lens, whichever lenses a figure shows. The order was validated for
# color-vision deficiency; the marker is the second channel.
STYLE = {"logit": ("#257de0", "o"), "j": ("#f47230", "s"), "r": ("#00b894", "^"), "jpp": ("#f2a600", "D"),
         "template": ("#ee7fac", "v"), "oracle": ("#008a17", "P"), "full_residual": (MUTED, "X")}
NAMES = {"logit": "Logit Lens", "j": "J-Lens", "r": "R-Lens", "jpp": "J++ Lens", "template": "Template Lens",
         "oracle": "Oracle Lens", "full_residual": "Whole residual"}
BLUES = LinearSegmentedColormap.from_list("cognilens", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
_FONT = {"font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
         "ytick.color": MUTED, "font.size": 9}


class NothingToPlotError(ValueError):
    """The experiment has no data for the requested figure."""


def _lenses(names) -> list[str]:
    present = set(names)
    return [n for n in STYLE if n in present]


def _figure(title: str, note: str, width=7.2, height=4.2):
    figure = Figure(figsize=(width, height), dpi=160, facecolor="white", layout="constrained")
    axes = figure.add_subplot()
    axes.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(length=0)
    axes.set_axisbelow(True)
    figure.supxlabel(note, fontsize=7, color=MUTED, x=0.01, ha="left")
    return figure, axes


def _note(results: Any, extra: str) -> str:
    identity = results.manifest["identity"]
    return (f"{extra}\n{identity['model']['name']}, {identity['model']['precision'].removeprefix('torch.')}, "
            f"seed {identity['seed']}, {results.statistics['num_examples']} examples, "
            f"split {identity['split']}, top-{identity['analysis']['top_k']}")


def _confidence(results: Any) -> str:
    return f"{results.manifest['identity']['analysis']['confidence_level']:.0%} bootstrap intervals"


def _intervals(axes, rows: list[tuple[str, str, dict]], reference: float | None = 0.0) -> None:
    """One dot and interval per row: ``(row label, lens, interval)``."""
    y = np.arange(len(rows))[::-1]
    for at, (_, lens, value) in zip(y, rows, strict=True):
        color, marker = STYLE.get(lens, (INK, "o"))
        axes.plot([value["low"], value["high"]], [at, at], color=color, lw=2, solid_capstyle="round")
        axes.plot(value["estimate"], at, marker, color=color, ms=8, mec="white", mew=1.2)
    axes.set_yticks(y, [label for label, *_ in rows])
    axes.set_ylim(-0.7, len(rows) - 0.3)
    axes.grid(axis="x", color=GRID, lw=0.8)
    if reference is not None:
        axes.axvline(reference, color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=0)


def _heatmap(figure, axes, grid: np.ndarray, rows: list[str], columns: list[str], label: str) -> None:
    axes.set_facecolor(EMPTY)  # shows through where nothing was measured
    image = axes.imshow(np.ma.masked_invalid(grid), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    axes.set_xticks(range(len(columns)), columns)
    axes.set_yticks(range(len(rows)), rows)
    axes.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    axes.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    axes.grid(which="minor", color="white", lw=2)
    axes.tick_params(which="minor", length=0)
    for (i, j), value in np.ndenumerate(grid):
        if len(columns) <= 12:
            missing = np.isnan(value)
            axes.text(j, i, "n/a" if missing else f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color=MUTED if missing else "white" if value > 0.45 else INK)
    bar = figure.colorbar(image, ax=axes, shrink=0.9)
    bar.set_label(label, color=MUTED)
    bar.outline.set_visible(False)


def _need(rows: list, what: str) -> list:
    if not rows:
        raise NothingToPlotError(f"This experiment has no {what}, so there is nothing to plot.")
    return rows


def _recall(results):
    rows = _need([r for r in results.statistics["readouts"]["by_layer"] if r["n"]], "scored readouts")
    figure, axes = _figure("Concept recall by layer", _note(results, f"Shaded: {_confidence(results)}. Concepts a "
                                                            "lens cannot represent are excluded."))
    for lens in _lenses(r["lens"] for r in rows):
        mine = [r for r in rows if r["lens"] == lens]
        color, marker = STYLE[lens]
        x = [r["layer"] for r in mine]
        axes.fill_between(x, [r["recall"]["low"] for r in mine], [r["recall"]["high"] for r in mine], color=color,
                          alpha=0.1, lw=0)
        axes.plot(x, [r["recall"]["estimate"] for r in mine], marker=marker, color=color, lw=2, ms=6, mec="white",
                  mew=0.8, label=f"{NAMES[lens]} (n={mine[0]['n']})")
    axes.set(xlabel="Layer", ylabel="Recall of the target concept", ylim=(-0.02, 1.02))
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(axis="y", color=GRID, lw=0.8)
    axes.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center left", bbox_to_anchor=(1, 0.5))
    return figure


def _availability(results):
    rows = _need([r for r in results.statistics["readouts"]["by_layer"] if r["n"]], "scored readouts")
    lenses, layers = _lenses(r["lens"] for r in rows), sorted({r["layer"] for r in rows})
    grid = np.full((len(lenses), len(layers)), np.nan)
    for r in rows:
        grid[lenses.index(r["lens"]), layers.index(r["layer"])] = r["recall"]["estimate"]
    figure, axes = _figure("Where the target concept can be read out",
                           _note(results, "Grey: not measured, because the lens does not cover that layer."))
    _heatmap(figure, axes, grid, [NAMES[n] for n in lenses], [str(x) for x in layers], "Recall")
    if len(layers) > 12:
        axes.set_xticks(range(0, len(layers), 5), [str(layers[i]) for i in range(0, len(layers), 5)])
    axes.set_xlabel("Layer")
    return figure


def _similarity(results):
    rows = _need(results.statistics["readouts"]["agreement"], "lens agreement data")
    lenses = _lenses(r["lens_a"] for r in rows)
    values: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        values.setdefault((r["lens_a"], r["lens_b"]), []).append(r["jaccard"])
    grid = np.array([[np.mean(values[a, b]) if (a, b) in values else np.nan for b in lenses] for a in lenses])
    figure, axes = _figure("Agreement between lenses", _note(results, "Overlap of top-k labels, averaged over shared "
                                                             "layers. Phrase and token labels rarely coincide."))
    _heatmap(figure, axes, grid, [NAMES[n] for n in lenses], [NAMES[n] for n in lenses], "Jaccard overlap")
    axes.tick_params(axis="x", rotation=30)
    return figure


def _causal_effect(results, group_by="lens"):
    rows = _need(results.statistics["interventions"]["ablation"], "ablation results")
    rows = sorted(rows, key=(lambda r: (r["layer"], r["lens"])) if group_by == "layer"
                  else (lambda r: (list(STYLE).index(r["lens"]), r["layer"])))
    figure, axes = _figure("Effect of removing each lens's concept direction",
                           _note(results, f"{_confidence(results)}. Zero: no more damage than a random change of the "
                                          "same size."), height=1.9 + 0.42 * len(rows))
    _intervals(axes, [(f"{NAMES[r['lens']]}, layer {r['layer']} (n={r['n']})", r["lens"],
                       r["excess_over_norm_matched"]) for r in rows])
    axes.set_xlabel("Extra drop in answer log-probability versus the norm-matched control (nats)")
    return figure


def _patching(results):
    rows = _need(results.statistics["interventions"]["patching"], "patching results")
    figure, axes = _figure("Patching in the counterpart prompt",
                           _note(results, _confidence(results)), height=1.9 + 0.42 * len(rows))
    _intervals(axes, [(f"{NAMES[r['lens']]}, layer {r['layer']} (n={r['n']})", r["lens"],
                       r["counterpart_logprob_gain"]) for r in rows])
    axes.set_xlabel("Gain in the counterpart answer's log-probability (nats)")
    return figure


def _recovery(results):
    rows = _need([r for r in results.statistics["interventions"]["restoration"] if r["recovery"]],
                 "restoration with enough damage to recover from")
    figure, axes = _figure("Recovery after restoring the ablated direction",
                           _note(results, f"{_confidence(results)}. 0: no recovery, 1: full recovery."),
                           height=1.9 + 0.42 * len(rows))
    _intervals(axes, [(f"{NAMES[r['lens']]}, layer {r['layer']} (n={r['n']})", r["lens"], r["recovery"])
                      for r in rows], 1.0)
    axes.set_xlabel("Recovery ratio")
    return figure


def _persistence(results):
    rows = _need(results.statistics["readouts"]["persistence"], "persistence data")
    order = _lenses(r["lens"] for r in rows)
    rows = sorted(rows, key=lambda r: order.index(r["lens"]), reverse=True)
    figure, axes = _figure("How long a concept stays readable", _note(results, "Mean longest run of measured layers "
                                                                      "with the concept in the top-k."),
                           height=1.9 + 0.42 * len(rows))
    axes.barh(range(len(rows)), [r["mean_layers"] for r in rows], 0.5, color=[STYLE[r["lens"]][0] for r in rows])
    for y, r in enumerate(rows):
        axes.annotate(f"{r['mean_layers']:.1f} of {r['layers_measured']}", (r["mean_layers"], y), xytext=(5, 0),
                      textcoords="offset points", va="center", fontsize=8, color=INK)
    axes.set_yticks(range(len(rows)), [f"{NAMES[r['lens']]} (n={r['n']})" for r in rows])
    axes.set_xlabel("Consecutive measured layers")
    axes.grid(axis="x", color=GRID, lw=0.8)
    axes.margins(x=0.15)
    return figure


def _tasks(results):
    rows = _need(results.statistics["baseline"]["tasks"], "scorable baseline examples")
    figure, axes = _figure("Unedited model accuracy by task", _note(results, _confidence(results)),
                           height=1.9 + 0.42 * len(rows))
    _intervals(axes, [(f"{r['task'].replace('_', ' ')} (n={r['accuracy']['n']})", "", r["accuracy"]) for r in rows],
               None)
    axes.set(xlabel="Accuracy of the next token", xlim=(-0.03, 1.03))
    return figure


def _effect_size(results):
    rows = _need([r for r in results.statistics["interventions"]["ablation"] if r["effect_size_dz"] is not None],
                 "ablation effect sizes")
    figure, axes = _figure("Standardized ablation effect", _note(results, "Cohen's dz against the norm-matched "
                                                                 "control. p: Holm-adjusted permutation test."),
                           height=1.9 + 0.42 * len(rows))
    y = np.arange(len(rows))[::-1]
    for at, r in zip(y, rows, strict=True):
        color, marker = STYLE[r["lens"]]
        axes.plot(r["effect_size_dz"], at, marker, color=color, ms=9, mec="white", mew=1.2)
        axes.annotate(f"p={r['p_holm']:.3f}", (r["effect_size_dz"], at), xytext=(9, 0), textcoords="offset points",
                      va="center", fontsize=8, color=MUTED)
    axes.set_yticks(y, [f"{NAMES[r['lens']]}, layer {r['layer']} (n={r['n']})" for r in rows])
    axes.set_ylim(-0.7, len(rows) - 0.3)
    axes.axvline(0, color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=0)
    axes.grid(axis="x", color=GRID, lw=0.8)
    axes.margins(x=0.2)
    axes.set_xlabel("Cohen's dz")
    return figure


PLOTS = {"recall": _recall, "availability": _availability, "similarity": _similarity, "causal_effect": _causal_effect,
         "patching": _patching, "recovery": _recovery, "persistence": _persistence, "task_accuracy": _tasks,
         "effect_size": _effect_size}


def _finish(figure: Figure, save_path: str | Path | None) -> Figure:
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with matplotlib.rc_context(_FONT):
            figure.savefig(save_path)
    return figure


def plot(results: Any, metric: str = "causal_effect", group_by: str = "lens", save_path: str | Path | None = None):
    """Draw one figure from :data:`PLOTS`. ``group_by='layer'`` applies to ``causal_effect``."""
    if metric not in PLOTS:
        raise ValueError(f"Unknown metric {metric!r}; available: {sorted(PLOTS)}")
    if group_by not in ("lens", "layer") or (group_by == "layer" and metric != "causal_effect"):
        raise ValueError(f"group_by={group_by!r} is not available for {metric!r}.")
    with matplotlib.rc_context(_FONT):
        figure = _causal_effect(results, group_by) if metric == "causal_effect" else PLOTS[metric](results)
    return _finish(figure, save_path)


def plot_precision(runs: Sequence[Any], save_path: str | Path | None = None) -> Figure:
    """Accuracy of runs that differ in precision or quantization. All must share a dataset."""
    if len({r.manifest["identity"]["dataset"]["sha256"] for r in runs}) != 1:
        raise ValueError("Precision comparisons need runs on the same dataset.")
    with matplotlib.rc_context(_FONT):
        rows = []
        for run in runs:
            model = run.manifest["identity"]["model"]
            label = model["precision"].removeprefix("torch.") + (" quantized" if model["quantization"] else "")
            rows += [(f"{t['task'].replace('_', ' ')}, {label}", "", t["accuracy"])
                     for t in run.statistics["baseline"]["tasks"]]
        rows.sort(key=lambda r: r[0])
        figure, axes = _figure("Accuracy by precision", _note(runs[0], _confidence(runs[0])),
                               height=1.9 + 0.36 * len(rows))
        _intervals(axes, rows, None)
        axes.set(xlabel="Accuracy of the next token", xlim=(-0.03, 1.03))
    return _finish(figure, save_path)


def plot_interactive(results: Any):
    """Recall by layer as a Plotly figure with hover details."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError('Interactive figures need: pip install "cognilens[visualization]"') from exc
    rows = _need([r for r in results.statistics["readouts"]["by_layer"] if r["n"]], "scored readouts")
    figure = go.Figure(layout={"template": "plotly_white", "hovermode": "x unified",
                               "title": "Concept recall by layer", "xaxis_title": "Layer", "yaxis_title": "Recall"})
    for lens in _lenses(r["lens"] for r in rows):
        mine = [r for r in rows if r["lens"] == lens]
        figure.add_scatter(x=[r["layer"] for r in mine], y=[r["recall"]["estimate"] for r in mine],
                           name=NAMES[lens], mode="lines+markers", line={"color": STYLE[lens][0], "width": 2},
                           customdata=[r["n"] for r in mine], hovertemplate="%{y:.2f} (n=%{customdata})")
    return figure
