"""Render the five overview spectra in each Fig. 1 window."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import (
    AutoMinorLocator, FixedLocator, FormatStrFormatter, FuncFormatter, LogLocator, NullFormatter,
)
from scipy.ndimage import gaussian_filter1d

BLUE, GREEN, RED, MAGENTA = "#006FB8", "#228B64", "#B54764", "#D72F86"
ASD = r"ASD [Hz$^{-1/2}$]"
SMOOTH_SIGMA_BINS = 24


def style_axes(ax):
    ax.set_yscale("log")
    ax.tick_params(which="major", direction="in", length=3.5, width=0.65,
                   top=True, right=True, pad=3)
    ax.tick_params(which="minor", direction="in", length=2, width=0.50,
                   top=True, right=True)


def overview(fig, data, height):
    ax = fig.add_axes([0.125, 3.40 / height, 0.801, 2.31 / height])
    f = data["overview_f_hz"]
    valid = (f >= 1e-4) & (f <= 1e-2)
    ax.plot(f, np.sqrt(data["overview_raw_power"]), color="0.55", lw=0.3, zorder=1,
            label="data (foreground + noise + MBHB)")
    ax.plot(f, np.sqrt(data["overview_noise_psd"]), color=RED, ls="--", lw=1.2,
            zorder=3, label="instrument noise (design)")
    ax.plot(data["overview_native_f_hz"], data["overview_native_h_asd"],
            color=MAGENTA, lw=1.0, zorder=4, label="injected MBHB signal")
    ax.plot(f[valid], np.sqrt(data["overview_clean_power"][valid]), color=BLUE,
            lw=0.65, zorder=2.5, label="foreground-subtracted data")
    ax.plot(f[valid], np.sqrt(data["overview_oracle_power"][valid]), color=GREEN,
            lw=0.65, ls="--", zorder=2.7, label=r"foreground-free data ($h+n$)")
    ax.set_xscale("log")
    style_axes(ax)
    ax.set_xlim(1e-4, 2e-2)
    ax.set_ylim(1.0123627844450854e-23, 7.6254934188094e-18)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel(ASD)

    legend = ax.legend(loc="upper left", handlelength=1.8)
    fig.canvas.draw()
    legend_bounds = legend.get_window_extent().transformed(ax.transAxes.inverted())
    for letter, center in zip("abcd", data["centers_hz"]):
        x = ax.transAxes.inverted().transform(ax.get_xaxis_transform().transform((center, 0)))[0]
        top = legend_bounds.y0 - 0.025 if legend_bounds.x0 <= x <= legend_bounds.x1 else 1
        ax.vlines(center, 0, top, transform=ax.get_xaxis_transform(),
                  color="0.46", lw=0.55, linestyles=(0, (3, 3)), zorder=0.5)
        ax.text(center, 0.035, f"({letter})", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=5)


def asd_level(power):
    """Average the periodogram with Gaussian weights, then convert to ASD."""
    return np.sqrt(gaussian_filter1d(power, sigma=SMOOTH_SIGMA_BINS, mode="reflect"))


def local_spectra(ax, frequency, curves, center_mhz):
    raw, noise, injected, subtracted, reference = curves
    narrow = frequency.size == 512
    ax.plot(frequency, raw, color="0.55", lw=0.55 if narrow else 0.8, zorder=1)
    ax.plot(frequency, noise, color=RED, ls="--", lw=1.10, zorder=3)
    ax.plot(frequency, injected, color=MAGENTA, lw=1.05, zorder=4)
    ax.plot(frequency, subtracted, color=BLUE, lw=0.63 if narrow else 1.10, zorder=5)
    ax.plot(frequency, reference, color=GREEN, ls=(0, (3, 2)),
            lw=0.55 if narrow else 0.95, zorder=6)
    style_axes(ax)
    padding = 0.0074 * (frequency[-1] - frequency[0])
    ax.set_xlim(frequency[0] - padding, frequency[-1] + padding)
    if narrow:
        ticks = np.round(center_mhz, 3) + np.array([-0.006, -0.002, 0.002, 0.006])
        precision = "%.3f"
    else:
        ticks = np.round(center_mhz, 2) + np.array([-0.06, -0.02, 0.02, 0.06])
        precision = "%.2f"
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FormatStrFormatter(precision))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))


def format_y_axis(ax, ticks, minor=True):
    ax.yaxis.set_major_locator(FixedLocator(ticks))

    def scientific(asd, _):
        exponent = int(np.floor(np.log10(asd)))
        return rf"${asd / 10.0**exponent:.3g}\times10^{{{exponent}}}$"

    ax.yaxis.set_major_formatter(FuncFormatter(scientific))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10))
                               if minor else FixedLocator([]))
    ax.yaxis.set_minor_formatter(NullFormatter())


def axis_break(ax, edge):
    # Keep the diagonal marks the same size in the two unequal strips.
    inverse = ax.transAxes.inverted()
    origin = inverse.transform((0, 0))
    dx, dy = inverse.transform((3.2, 3.2)) - origin
    for x in (0, 1):
        ax.plot([x - dx, x + dx], [edge - dy, edge + dy],
                transform=ax.transAxes, color="0.1", lw=0.65, clip_on=False, zorder=10)


def local_panel(fig, data, index, height):
    x0 = [0.125, 0.576][index % 2]
    bottom = [1.94, 0.40][index // 2]
    panel_height = 0.94 if index < 2 else 1.12
    frequency = data["f_hz"] * 1e3
    center = frequency[frequency.size // 2]
    display_asd = np.sqrt if index == 3 else asd_level
    curves = [
        display_asd(data["raw_power"]),
        np.sqrt(data["psd"]),
        np.sqrt(data["p_h"]),
        display_asd(data["clean_power"]),
        display_asd(data["oracle_power"]),
    ]

    # The breaks fall between groups of traces that stay disjoint
    # throughout the window. Only the design curve in (b) is below view.
    upper_indices = [(0, 1, 2, 3, 4), (0,), (0, 1, 2, 3, 4), (0, 1, 3, 4)][index]
    lower_indices = {1: (2, 3, 4), 3: (2,)}
    strip_height = {1: 0.55, 3: 0.20}.get(index, 0)
    gap = 0.065 if strip_height else 0
    ax = fig.add_axes([x0, (bottom + strip_height + gap) / height,
                       0.350, (panel_height - strip_height - gap) / height])
    local_spectra(ax, frequency, curves, center)
    visible_levels = np.concatenate([curves[k] for k in upper_indices])
    ax.set_ylim(visible_levels.min() * 0.89,
                visible_levels.max() * (5.5 if index == 3 else 1.11))
    upper_ticks = [
        [4e-23, 7e-23, 1.2e-22, 2e-22],
        [6e-21, 1e-20],
        [1.4e-22, 2e-22, 3e-22, 5e-22],
        [1e-22, 1e-21, 1e-20, 1e-19],
    ]
    format_y_axis(ax, upper_ticks[index])

    ax.set_title(f"({'abcd'[index]})", loc="left", pad=4.8)
    if index % 2 == 0:
        ax.set_ylabel(ASD)

    frequency_axis = ax
    if strip_height:
        lower = fig.add_axes([x0, bottom / height, 0.350, strip_height / height])
        local_spectra(lower, frequency, curves, center)
        detail = np.concatenate([curves[k] for k in lower_indices[index]])
        lower.set_ylim(detail.min() * 0.985, detail.max() * 1.018)
        assert lower.get_ylim()[1] < ax.get_ylim()[0]
        lower_ticks = {1: [2.8e-21, 3e-21, 3.2e-21], 3: [1.4e-26]}
        format_y_axis(lower, lower_ticks[index], minor=False)
        lower.spines["top"].set_visible(False)
        lower.tick_params(axis="x", which="both", top=False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        axis_break(ax, 0)
        axis_break(lower, 1)
        frequency_axis = lower
    if index >= 2:
        frequency_axis.set_xlabel("Frequency [mHz]")


def draw_figure_1(data_dir, output=None):
    """Build the A-channel spectra and optionally save the paper layout."""
    with np.load(data_dir / "overview.npz", allow_pickle=False) as source:
        data = dict(source)
    with np.load(data_dir / "windows_abc.npz", allow_pickle=False) as source:
        local = dict(source)
    np.testing.assert_array_equal(local["f_hz"][:, 2560], data["centers_hz"][:3])

    with np.load(data_dir / "window_d.npz", allow_pickle=False) as source:
        original_d = dict(source)
    np.testing.assert_array_equal(original_d["f_hz"][256], data["centers_hz"][3])

    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.linewidth": 0.6,
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }):
        height = 5.88
        fig = plt.figure(figsize=(7.057, height))
        overview(fig, data, height)
        keys = ("f_hz", "raw_power", "psd", "p_h", "clean_power", "oracle_power")
        for index in range(3):
            spectrum = {key: local[key][index] for key in keys}
            local_panel(fig, spectrum, index, height)
        local_panel(fig, original_d, 3, height)
        if output is not None:
            fig.savefig(output, bbox_inches="tight", pad_inches=0.075)
    return fig
