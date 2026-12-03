#!/usr/bin/env python3
"""Replot the archived six-panel 16-source coverage diagnostic."""

import json
from statistics import NormalDist

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FixedLocator, StrMethodFormatter
import numpy as np


NOMINAL_LEVELS = np.linspace(0.005, 0.995, 199)
NOISE_KEYS = ("log10_Aacc", "log10_Aoms")
BAND = "#DEE2E4"
COLORS = ("#006FB8", "#D72F86", "#714C76", "#917548", "#36736B", "#52616B")
STROKES = ("-", (0, (4.2, 1.3)), (0, (2.8, 1.2)),
           (0, (4.0, 1.05, 1.1, 1.05)), (0, (1.2, 1.15)),
           (0, (5.0, 1.1, 1.2, 1.1, 1.2, 1.1)))
LABELS = (
    (r"$\lg A_{\rm acc}$", r"$\lg A_{\rm oms}$"),
    (r"$\lg\mathcal{M}_c$", r"$q$", r"$\chi_{1z}$", r"$\chi_{2z}$", r"$t_c$"),
    (r"$\phi_c$", r"$\lg D_L$", r"$\cos\iota$", r"$\lambda$", r"$\sin\beta$", r"$\psi$"),
)



def coverage(pulls, widths, radii):
    """Fraction of injected values inside a Gaussian interval at each level."""
    return np.mean(np.abs(pulls[:, None, :]) <= radii[None, :, None] * widths, axis=0)


def coverage_panels(data_dir, levels=NOMINAL_LEVELS):
    """Return statistical-only and calibrated panels at the requested levels."""
    with np.load(data_dir / "confirmation_pulls.npz", allow_pickle=False) as archive:
        source = archive["source_pulls"]
        names = archive["source_parameter_names"]
        noise = archive["noise_pulls"]
        mixture = archive["mixture_pulls"]
        np.testing.assert_array_equal(names[1:4], archive["mixture_parameter_names"])
    if source.shape != (16, 11) or noise.shape != (16, 2) or mixture.shape != (16, 3):
        raise ValueError("Expected the 16 confirmation injections from the paper.")

    ratios = json.loads((data_dir / "systematic_ratios.json").read_text())
    inflation = np.sqrt(1.0 + np.square([ratios[key] for key in [*NOISE_KEYS, *names]]))
    hybrid = np.column_stack([source[:, 0], mixture, source[:, 4]])
    hybrid_widths = np.array([inflation[2], 1.0, 1.0, 1.0, inflation[6]])
    radii = np.array([NormalDist().inv_cdf((1.0 + level) / 2.0) for level in levels])
    return (
        (coverage(noise, 1.0, radii), coverage(source[:, :5], 1.0, radii),
         coverage(source[:, 5:], 1.0, radii)),
        (coverage(noise, inflation[:2], radii), coverage(hybrid, hybrid_widths, radii),
         coverage(source[:, 5:], inflation[7:], radii)),
    )


def draw_figure_6(data_dir, output=None):
    """Recompute the six coverage panels and optionally save the figure."""
    panels = coverage_panels(data_dir)
    with plt.rc_context({
        "font.family": "STIXGeneral", "font.size": 9, "mathtext.fontset": "stix",
        "axes.edgecolor": "#262626", "axes.linewidth": 0.65, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.3, "pdf.fonttype": 42,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    }):
        fig, axes = plt.subplots(2, 3, figsize=(7.05, 4.60), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.083, right=0.950, top=0.837, bottom=0.112, wspace=0.120, hspace=0.133)
        width = 2.0 * np.sqrt(NOMINAL_LEVELS * (1.0 - NOMINAL_LEVELS) / 16)
        lower = np.clip(NOMINAL_LEVELS - width, 0.0, 1.0)
        upper = np.clip(NOMINAL_LEVELS + width, 0.0, 1.0)
        major = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

        for row, column in np.ndindex(axes.shape):
            ax = axes[row, column]
            ax.fill_between(NOMINAL_LEVELS, lower, upper, color=BAND, linewidth=0.0)
            ax.plot([0, 1], [0, 1], color="#636363", linestyle=(0, (2.0, 2.0)), linewidth=0.65)
            for k, y in enumerate(panels[row][column].T):
                ax.plot(NOMINAL_LEVELS, y, color=COLORS[k], linestyle=STROKES[k], linewidth=1.10)
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.xaxis.set_major_locator(FixedLocator(major))
            ax.yaxis.set_major_locator(FixedLocator(major))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(which="major", length=3.0, width=0.65, pad=3)
            ax.tick_params(which="minor", length=1.7, width=0.5)
            letter = "abcdef"[3 * row + column]
            ax.text(0.963, 0.052, f"({letter})", transform=ax.transAxes,
                    ha="right", va="bottom", color="#262626", fontsize=9.2)

        titles = ("Instrumental noise", "Intrinsic parameters", "Extrinsic parameters")
        for column, ax in enumerate(axes[0]):
            handles = [
                Line2D([], [], color=COLORS[k], linestyle=STROKES[k], linewidth=1.1, label=label)
                for k, label in enumerate(LABELS[column])
            ]
            if column == 0:
                handles.append(Patch(facecolor=BAND, edgecolor="none",
                                     label=r"binomial $2\sigma$ ($N=16$)"))
            ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.045),
                      frameon=False, ncol=(2 if column == 0 else 3),
                      handlelength=2.1, handletextpad=0.45, columnspacing=0.8,
                      borderpad=0.0, labelspacing=0.36)
            x = 0.5 * (ax.get_position().x0 + ax.get_position().x1)
            fig.text(x, 0.960, titles[column], ha="center", va="center", fontsize=10)

        for row, label in enumerate(("Statistical only", "Calibrated")):
            y = 0.5 * (axes[row, 2].get_position().y0 + axes[row, 2].get_position().y1)
            fig.text(0.974, y, label, rotation=270, ha="center", va="center", fontsize=9)
        fig.text(0.517, 0.047, "Central credible level", ha="center", va="center")
        fig.text(0.021, 0.469, "Empirical coverage", ha="center", va="center", rotation=90)
        if output is not None:
            fig.savefig(output)
    return fig
