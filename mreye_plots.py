"""In-memory calibration and direction figures for the MREye notebooks."""

import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator, MultipleLocator
import numpy as np

from mreye_dataload import DATASET_LABELS, TEST_DATASETS


_COLORS = {"search": "#444444", "pursuit1": "#1f77b4", "pursuit2": "#ff7f0e", "pursuit3": "#9467bd"}


def _serif(*preferred):
    available = {font.name for font in fontManager.ttflist}
    return next(name for name in (*preferred, "Liberation Serif", "DejaVu Serif") if name in available)


def _padded_limits(values):
    low, high = np.min(values), np.max(values)
    span = high - low if high > low else max(abs(high), 1e-6)
    return max(0.0, low - 0.06 * span), high + 0.06 * span


def _inside_ticks(limits, n_bins=4):
    ticks = MaxNLocator(nbins=n_bins, min_n_ticks=3).tick_values(*limits)
    return ticks[(ticks >= limits[0]) & (ticks <= limits[1])]


def _calibration_curves(results):
    keys = ("bin_mvar", "bin_rmse", "removal_fractions", "sparsification_est", "sparsification_oracle")
    curves = {}
    for name in TEST_DATASETS:
        values = tuple(np.asarray(results[name][key], dtype=float) for key in keys)
        rmv, rmse, fractions, estimated, oracle = values
        if not (rmv.ndim == fractions.ndim == 1 and rmv.size and fractions.size
                and rmv.shape == rmse.shape and fractions.shape == estimated.shape == oracle.shape):
            raise ValueError(f"Unexpected curve shapes for {name}.")
        if not all(np.isfinite(value).all() for value in values):
            raise ValueError(f"Non-finite curve values for {name}.")
        if not np.allclose(fractions, np.linspace(0, 1, fractions.size, endpoint=False)):
            raise ValueError(f"Unexpected removal fractions for {name}.")
        curves[name] = values
    return curves


def _calibration_figure(results):
    curves = _calibration_curves(results)
    maximum = max(series.max() for values in curves.values() for series in values[3:])
    nause_ylim = (0., 1.04 if maximum <= 1. + 1e-9 else maximum * 1.04)
    blue, edge, coral, fill = "#377EB8", "#24557F", "#D18670", "#CCE2F8"
    ence_xlim = _padded_limits(np.concatenate([values[0] for values in curves.values()]))
    ence_ylim = _padded_limits(np.concatenate([ence_xlim, *(values[1] for values in curves.values())]))
    ence_xticks, ence_yticks = _inside_ticks(ence_xlim), _inside_ticks(ence_ylim)
    nause_ticks = np.linspace(0, 1, 6) if nause_ylim[1] <= 1.04 else _inside_ticks(nause_ylim, 5)
    legend_style = dict(frameon=False, borderaxespad=.21, borderpad=0, handlelength=1.,
                        handletextpad=.30, labelspacing=.12, numpoints=1)

    # Original three-column paper layout with square calibration panels.
    fig = plt.figure(figsize=(7.16, 4.75), dpi=300)
    grid = fig.add_gridspec(2, len(TEST_DATASETS), left=.101, right=.975, top=.91, bottom=.094,
                            height_ratios=[1, .718], wspace=.18, hspace=.425)
    for col, name in enumerate(TEST_DATASETS):
        rmv, rmse, fractions, estimated, oracle = curves[name]
        ence, nause = fig.add_subplot(grid[0, col]), fig.add_subplot(grid[1, col])
        for ax in (ence, nause):
            ax.grid(True, color="#E6E6E6", linewidth=.61)
            ax.tick_params(direction="out", length=3.46, width=1.06, pad=3.07, labelleft=col == 0)
            ax.tick_params(axis="x", pad=1.06)

        ence.plot(ence_xlim, ence_xlim, ls="--", lw=1.82, color=coral, label="Ideal")
        order = np.argsort(rmv, kind="stable")
        ence.plot(rmv[order], rmse[order], lw=1.82, color=blue, label="Estimated", zorder=2)
        ence.scatter(rmv, rmse, s=39, color=blue, edgecolors=edge, linewidths=.54, alpha=.85, zorder=3)
        ence.set(xticks=ence_xticks, yticks=ence_yticks, xlim=ence_xlim, ylim=ence_ylim)
        ence.set_box_aspect(1)
        ence.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ence.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ence.set_title(f"ENCE = {results[name]['ence']:.2%}", y=1., pad=2.88)
        ence.legend(loc="best", **legend_style)

        nause.fill_between(fractions, estimated, oracle, color=fill, alpha=.45, lw=0, zorder=1)
        nause.plot(fractions, estimated, color=blue, marker="o", ms=4, mew=.67, lw=1.82,
                   label="Estimated", zorder=3)
        nause.plot(fractions, oracle, color="black", ls="--", marker="x", ms=4, mew=1.15,
                   lw=1.63, label="Oracle", zorder=2)
        nause.set(xticks=np.linspace(0, 1, 6), yticks=nause_ticks, xlim=(-.03, 1), ylim=nause_ylim)
        nause.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        nause.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        endpoints = nause.get_xticklabels()
        endpoints[0].set_horizontalalignment("left")
        endpoints[-1].set_horizontalalignment("right")
        nause.set_title(f"nAUSE = {results[name]['nause']:.4f}", y=1., pad=2.88)
        handles, labels = nause.get_legend_handles_labels()
        nause.legend(handles[::-1], labels[::-1], loc="lower left", **legend_style)
        if col == 0:
            ence.set_ylabel("Observed error (RMSE)", labelpad=2.4)
            nause.set_ylabel("Normalized MAE", labelpad=2.4)
            fig.align_ylabels([ence, nause])
        if col == 1:
            ence.set_xlabel("Estimated uncertainty (RMV)", labelpad=1.44)
            nause.set_xlabel("Fraction removed", labelpad=1.44)
        pos = grid[0, col].get_position(fig)
        fig.text((pos.x0 + pos.x1) / 2, .974, DATASET_LABELS[name], ha="center", va="center",
                 fontsize=15.3, fontweight="bold")
    return fig


def plot_calibration(calibrated):
    """Plot calibration and sparsification curves for all three test domains."""
    with plt.rc_context({"font.family": _serif(), "font.size": 12.5, "axes.titlesize": 13.45,
                         "axes.labelsize": 12.5, "axes.linewidth": 1.25, "axes.axisbelow": True,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "figure.autolayout": False, "figure.constrained_layout.use": False}):
        return _calibration_figure(calibrated)


def _scatter(ax, domain, features, tau, limits, row):
    x, y = features["D_RMiC"], features["target_delta"]
    accepted = np.abs(x) >= tau
    color = _COLORS[domain]
    xmax, ymax = limits
    ax.set_box_aspect(1 / 1.4)
    ax.fill_between([-xmax, -tau], -ymax, 0, color="#2ca25f", alpha=.09, lw=0)
    ax.fill_between([tau, xmax], 0, ymax, color="#2ca25f", alpha=.09, lw=0)
    ax.scatter(x[~accepted], y[~accepted], color="#929292", s=1.15, alpha=.30, linewidths=0)
    ax.scatter(x[accepted], y[accepted], color=color, s=4.5, alpha=.36, linewidths=0)
    ax.axhline(0, color=".4", lw=.65)
    ax.axvline(0, color=".6", lw=.55)
    if tau > 0:
        for boundary in (-tau, tau):
            ax.axvline(boundary, color=".35", ls="--", lw=1)
    ax.set(xlim=(-xmax, xmax), ylim=(-ymax, ymax), xlabel=r"$D_{\mathrm{RMiC}}$", ylabel="Signed error")
    ax.set_title(DATASET_LABELS[domain], color=color, fontsize=11, pad=5)
    score = f"{row.bacc:.2%}" if np.isfinite(row.bacc) else "N/A"
    acc = f"{row.acc:.2%}" if np.isfinite(row.acc) else "N/A"
    ax.annotate(f"BAcc {score}   Acc {acc}   Acceptance {row.accept_rate:.2%}",
                (.5, 0), xycoords="axes fraction", xytext=(0, -32), textcoords="offset points",
                ha="center", va="top", fontsize=8.5, annotation_clip=False)


def _gain_axis(ax, curve):
    ax.set_box_aspect(1)
    if curve is None:
        ax.set_axis_off()
        ax.text(.5, .5, r"$\tau = 0$" + "\nRelative threshold undefined",
                ha="center", va="center", transform=ax.transAxes)
        return
    ax.set_axisbelow(True)
    endpoints = []
    for name in ("search", *TEST_DATASETS):
        part = curve[curve.domain_id.eq(name)]
        color = _COLORS[name]
        ax.plot(part.grid_value, part.gain_display, color=color, lw=1.65)
        end = part.iloc[-1]
        if np.isfinite(end.gain_raw):
            ax.scatter([1], [end.gain_raw], s=25, color=color, edgecolors="white", lw=.6, zorder=4)
            endpoints.append((end.gain_raw, end.bacc, color))
    # Reserve space above the curves for one label per available endpoint.
    low = min(-.02, curve.gain_display.min() - .015)
    height_pt = ax.get_position().height * ax.figure.get_figheight() * 72
    step = 14 / height_pt
    reserved = step * (len(endpoints) + .35)
    high = max(.27, low + (curve.gain_display.max() - low) / (1 - reserved))
    ax.set(xlim=(-.05, 1.05), ylim=(low, high), xlabel="Relative threshold",
           ylabel="BAcc gain over full coverage")
    ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    ax.yaxis.set_major_locator(MultipleLocator(.05 if high - low < .4 else .1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: "0" if abs(y) < 1e-10 else f"{y:.2f}"))
    for i, (gain, absolute, color) in enumerate(sorted(endpoints, reverse=True)):
        y = high - (i + .7) * step * (high - low)
        ax.annotate(f"{absolute:.2%}", (1, gain), xytext=(.78, y),
                    ha="right", va="center", fontsize=10, color=color, zorder=5,
                    arrowprops=dict(arrowstyle="-", color=color, lw=.85, relpos=(1, .5),
                                    patchA=None, shrinkA=.5, shrinkB=3))


def plot_bacc(result):
    """Return three test-domain scatter plots and a BAcc gain panel in one figure."""
    if result.get("policy") is None:
        raise ValueError("No feasible source validation threshold.")
    tau = result["policy"]["tau_abs"]
    features = result["features"]
    limits = (max(.02, tau, *(np.abs(features[d]["D_RMiC"]).max() for d in TEST_DATASETS)) * 1.045,
              max(.02, *(np.abs(features[d]["target_delta"]).max() for d in TEST_DATASETS)) * 1.045)
    details = result["details"].query("policy == 'source_tau'").set_index("domain_id")
    with plt.rc_context({"font.family": _serif("Times New Roman"), "font.size": 10, "axes.labelsize": 11,
                         "axes.labelpad": 2, "axes.linewidth": 1, "mathtext.fontset": "stix",
                         "axes.facecolor": "white", "figure.facecolor": "white",
                         "figure.autolayout": False, "figure.constrained_layout.use": False}):
        fig, grid = plt.subplots(2, 2, figsize=(7.6, 6.85))
        fig.subplots_adjust(left=.085, right=.98, top=.895, bottom=.11, wspace=.34, hspace=.49)
        axes = grid.ravel()
        for ax, domain in zip(axes, TEST_DATASETS):
            _scatter(ax, domain, features[domain], tau, limits, details.loc[domain])
        _gain_axis(axes[-1], result["curves"])
        for ax in axes:
            ax.grid(color="#d9dfe3", ls=":", lw=.7)
        handles = [Line2D([], [], lw=1.55 if tau > 0 else 0, marker="o", ms=4,
                          color=_COLORS[d], label=DATASET_LABELS[d]) for d in TEST_DATASETS]
        if tau > 0:
            handles.insert(0, Line2D([], [], ls="none", marker="o", color="#929292", ms=4, label="Rejected"))
            handles.append(Line2D([], [], lw=1.55, color=_COLORS["search"], label=DATASET_LABELS["search"]))
        fig.legend(handles=handles, loc="upper center", frameon=False, ncol=len(handles), fontsize=9.5,
                   handlelength=1.2, columnspacing=.8, handletextpad=.35, borderaxespad=.25)
        return fig
