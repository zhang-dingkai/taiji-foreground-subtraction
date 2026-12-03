"""Redraw the segment generalization and calibration-transfer figures."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FuncFormatter
import numpy as np


BLUE = "#006FB8"
MAGENTA = "#D72F86"
SLATE = "#52616B"
STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.66,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.62,
    "ytick.major.width": 0.62,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.width": 0.50,
    "ytick.minor.width": 0.50,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "pdf.fonttype": 42,
}

POPULATIONS = (
    "ID-CNF", "JIT-0.25", "AMP+0.5", "AMP-0.5", "FDOT+0.5",
    "DENSEx1.5", "SPARSEx0.5", "BRIGHTx1.5",
)
NOISE_STYLES = (
    ("DIAG-NOMINAL", BLUE, "o"),
    ("CORR-NOMINAL", MAGENTA, "s"),
    ("DIAG-SCALE", SLATE, "^"),
)
PROFILE_STYLES = (("ID-CNF", BLUE), ("AMP+0.5", MAGENTA), ("DENSEx1.5", SLATE))

ORACLE = "oracle_idcnf_corr"
POSTERIOR_CASES = (
    ("noncal_idcnf_corr", -0.22),
    ("aware_idcnf_corr", 0.22),
    ("noncal_amp05_corr", 0.98),
    ("aware_amp05_corr", 1.42),
    ("noncal_dense15_corr", 2.18),
    ("aware_dense15_corr", 2.62),
    (ORACLE, 3.60),
)
NOISE_PARAMS = (
    ("lgAacc", r"$\lg A_{\rm acc}$", BLUE, "o"),
    ("lgAoms", r"$\lg A_{\rm oms}$", MAGENTA, "s"),
)
INTRINSIC_PARAMS = (
    ("log10_chirp_mass", r"$\lg\mathcal{M}_c$", BLUE, "o"),
    ("mass_ratio", r"$q$", MAGENTA, "s"),
    ("spin_1z", r"$\chi_{1z}$", SLATE, "^"),
    ("spin_2z", r"$\chi_{2z}$", "#2F6F68", "D"),
    ("coalescence_time", r"$t_c$", "#776198", "P"),
)


def _prepare_axis(ax):
    ax.grid(False, which="both", axis="both")
    ax.tick_params(which="both", top=True, right=True)
    ax.set_axisbelow(True)
    if ax.get_yscale() == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def _point_values(cells, noise, metric):
    rows = [cells[f"{population}|{noise}"][metric] for population in POPULATIONS]
    centers = [row["mean"] for row in rows]
    lower = [row["mean"] - row["ci95"][0] for row in rows]
    upper = [row["ci95"][1] - row["mean"] for row in rows]
    return centers, [lower, upper]


def _draw_segment_points(ax, cells, metric):
    xs = np.arange(len(POPULATIONS))
    for index, (noise, color, marker) in enumerate(NOISE_STYLES):
        offset = (index - 1) * 0.22
        adjusted = metric == "Q" and noise == "DIAG-SCALE"
        label = noise + (r" ($Q_{\rm true}$)" if adjusted else "")
        y, errors = _point_values(cells, noise, "Q_true" if adjusted else metric)
        ax.errorbar(xs + offset, y, yerr=errors, fmt=marker, ms=3.6, color=color,
                    lw=0, elinewidth=0.9, capsize=1.6, label=label)
    if metric == "Q":
        nominal, errors = _point_values(cells, "DIAG-SCALE", "Q")
        ax.errorbar(xs + 0.22, nominal, yerr=errors, marker="^", ms=3.6, mfc="none",
                    ls="none", color=SLATE, elinewidth=0.9, capsize=1.6,
                    label=r"DIAG-SCALE ($Q_{\rm nominal}$)")
        ax.axhline(1.0, color=SLATE, lw=0.7, ls=":", zorder=0)
    ax.set_xticks(xs, POPULATIONS, rotation=34, ha="right", rotation_mode="anchor")


def _draw_frequency_profiles(ax, profile):
    edges = np.asarray(profile["fedges"])
    centers = np.sqrt(edges[:-1] * edges[1:])
    for population, color in PROFILE_STYLES:
        for noise, style in (("DIAG-NOMINAL", "-"), ("CORR-NOMINAL", "--")):
            curve = profile["cells"][f"{population}|{noise}"]
            # An exponential periodogram has median ln(2) for unit mean.
            median = np.asarray(curve["median"], dtype=float) / np.log(2.0)
            ax.plot(centers, median, ls=style, color=color, lw=1.1,
                    label=f"{population}, {noise.split('-')[0]}")
            if population == "ID-CNF" and noise == "DIAG-NOMINAL":
                lo = np.asarray(curve["q16"], dtype=float) / np.log(2.0)
                hi = np.asarray(curve["q84"], dtype=float) / np.log(2.0)
                ax.fill_between(centers, lo, hi, color=color, alpha=0.14, lw=0)
    ax.axhline(1.0, color=SLATE, lw=0.68, ls=":", zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel(r"Median $2\Delta f\,|d-\hat g|^2/(S\ln 2)$")

    population_handles = [
        Line2D([0], [0], color=color, lw=1.4, label=population)
        for population, color in PROFILE_STYLES
    ]
    noise_handles = [
        Line2D([0], [0], color=SLATE, lw=1.4, ls=style, label=label)
        for label, style in (("DIAG", "-"), ("CORR", "--"))
    ]
    options = {"frameon": False, "borderaxespad": 0, "fontsize": 6.6,
               "columnspacing": 1.2, "handlelength": 2.4}
    left = ax.legend(handles=population_handles, loc="lower left",
                     bbox_to_anchor=(0.0, 1.015), ncol=3, **options)
    ax.add_artist(left)
    right = ax.legend(handles=noise_handles, loc="lower right",
                      bbox_to_anchor=(1.0, 1.015), ncol=2, **options)
    for legend in (left, right):
        for label in legend.get_texts():
            label.set_fontsize(7.3)


def _segments(cells, profile):
    fig = plt.figure(figsize=(7.05, 4.95))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.12], hspace=0.69, wspace=0.26,
                            left=0.104, right=0.985, bottom=0.105, top=0.875)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])

    _draw_segment_points(ax_a, cells, "rel_pooled")
    ax_a.set_ylabel(r"Relative foreground error $\|\hat g-g\|_w/\|g\|_w$")
    legend_a = ax_a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.015),
                           borderaxespad=0, ncol=3, columnspacing=0.9, handletextpad=0.35,
                           fontsize=6.4)
    _draw_segment_points(ax_b, cells, "Q")
    ax_b.set_ylabel(r"Residual whitened power $Q$")
    legend_b = ax_b.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.015),
                           borderaxespad=0, ncol=2, columnspacing=0.8, handletextpad=0.35,
                           fontsize=6.2)
    for legend in (legend_a, legend_b):
        for label in legend.get_texts():
            label.set_fontsize(7.1)
    _draw_frequency_profiles(ax_c, profile)
    for axis, label, x, y in ((ax_a, "(a)", 0.02, 0.97), (ax_b, "(b)", 0.02, 0.97),
                              (ax_c, "(c)", 0.01, 0.96)):
        _prepare_axis(axis)
        axis.text(x, y, label, transform=axis.transAxes, va="top", fontsize=9.5)
    return fig


def _plot_intervals(ax, cases, truths, params, intrinsic):
    source_key = "params" if intrinsic else None
    spread = 0.24 if intrinsic else 0.085
    dotsize = 3.8 if intrinsic else 4.2
    linewidth = 0.7 if intrinsic else 0.8
    edgewidth = 0.85 if intrinsic else 0.9
    capsize = 1.5 if intrinsic else 1.8
    oracle = cases[ORACLE][source_key] if intrinsic else cases[ORACLE]

    for offset, (key, label, color, marker) in zip(np.linspace(-spread, spread, len(params)), params):
        scale = 0.5 * (oracle[key]["q84"] - oracle[key]["q16"])
        for name, x in POSTERIOR_CASES:
            case = cases[name][source_key] if intrinsic else cases[name]
            record = case[key]
            median = record["median"]
            center = (median - truths[key]) / scale
            lower = (median - record["q16"]) / scale
            upper = (record["q84"] - median) / scale
            ax.errorbar(x + offset, center, yerr=[[lower], [upper]], fmt=marker,
                        ms=dotsize, color=color, mfc="white" if name.startswith("noncal_") else color,
                        mec=color, mew=edgewidth, elinewidth=linewidth, capsize=capsize, zorder=3)
        ax.plot([], [], marker, ms=dotsize, color=color, label=label, ls="none")


def _posterior_axis(ax, panel, ylabel):
    ax.axhspan(-1.0, 1.0, color="#B6BDC1", alpha=0.20, lw=0, zorder=0)
    ax.axhline(0.0, color=SLATE, lw=0.75, ls=":", zorder=1)
    for boundary in (0.60, 1.80, 3.00):
        ax.axvline(boundary, color="#B9BEC1", lw=0.50, ls=(0, (1.3, 2.2)), zorder=0)
    ax.set_ylabel(ylabel)
    ax.text(0.018, 0.965, panel, transform=ax.transAxes, va="top", fontsize=9.5)


def _posteriors(summary):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.05, 3.45),
                                      gridspec_kw={"width_ratios": [0.92, 1.28]})
    fig.subplots_adjust(left=0.100, right=0.985, bottom=0.145, top=0.775, wspace=0.31)
    cases = summary["cases"]
    truth = summary["truth"]

    _plot_intervals(ax_a, cases, truth["noise"], NOISE_PARAMS, intrinsic=False)
    _posterior_axis(ax_a, "(a)", r"Noise-amplitude offset $/\sigma_{\rm oracle}$")
    ax_a.set_yscale("symlog", linthresh=5.0, linscale=0.8)
    symlog_formatter = ax_a.yaxis.get_major_formatter()
    ax_a.yaxis.set_major_formatter(
        FuncFormatter(lambda value, tick: "" if abs(value) == 1 else symlog_formatter(value, tick)))
    ax_a.margins(y=0.12)
    options = {"frameon": False, "loc": "lower center", "bbox_to_anchor": (0.5, 1.035),
               "borderaxespad": 0, "fontsize": 7.2}
    ax_a.legend(ncol=2, handletextpad=0.35, columnspacing=1.0, **options)

    _plot_intervals(ax_b, cases, truth["theta_11d"], INTRINSIC_PARAMS, intrinsic=True)
    _posterior_axis(ax_b, "(b)", r"Intrinsic-parameter offset $/\sigma_{\rm oracle}$")
    ax_b.legend(ncol=5, handletextpad=0.25, columnspacing=0.8, **options)
    ax_b.margins(y=0.12)

    for ax in (ax_a, ax_b):
        ax.set_xlim(-0.55, 3.95)
        ax.set_xticks([0.0, 1.2, 2.4, 3.6], ["ID-CNF", "AMP+0.5", "DENSEx1.5", "oracle"],
                      rotation=15, ha="right", rotation_mode="anchor")
        _prepare_axis(ax)

    mode_handles = [
        Line2D([0], [0], marker="o", ls="none", color="#3F4B52",
               mfc=face, mec="#3F4B52", label=label)
        for face, label in (("white", "uncalibrated"), ("#3F4B52", "calibrated"))
    ]
    mode_legend = fig.legend(handles=mode_handles, frameon=False, loc="upper center",
                             bbox_to_anchor=(0.5, 0.92), ncol=2, handletextpad=0.35,
                             columnspacing=1.2)
    for label in mode_legend.get_texts():
        label.set_fontsize(7.6)
    return fig


def draw_figure_7(data_dir, output=None):
    """Return the segment generalization figure, optionally saving it."""
    data_dir = Path(data_dir)
    cells = json.loads((data_dir / "segment_summary.json").read_text())["cells"]
    profile = json.loads((data_dir / "freq_profile.json").read_text())
    with plt.rc_context(STYLE):
        fig = _segments(cells, profile)
        if output is not None:
            fig.savefig(output)
    return fig


def draw_figure_8(data_dir, output=None):
    """Return the calibration-transfer figure, optionally saving it."""
    summary = json.loads((Path(data_dir) / "pe_summary.json").read_text())
    with plt.rc_context(STYLE):
        fig = _posteriors(summary)
        if output is not None:
            fig.savefig(output)
    return fig
