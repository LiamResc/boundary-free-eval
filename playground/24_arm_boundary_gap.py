"""The boundary-gap experiment on the arm (stage G7): how much is it worth to be told *when* friction changes, and
when is it worth most?

    uv run python playground/24_arm_boundary_gap.py            # run whatever is missing, then print and draw
    uv run python playground/24_arm_boundary_gap.py --redraw   # print and draw from the saved runs only

The first full run takes about 1 h 40 min on 14 cores (about 7 300 runs of 156 s streams). Every finished run is
saved to outputs/arm_gap_runs.jsonl, so stopping and starting again carries on where it stopped, and --redraw takes
seconds. The experiment itself is in src/boundary_free/arm_experiment.py: tune each version's settings on training
streams for each noise level, then compare every version with told, stream by stream, on 40 test streams for every
combination of speed noise and change size.

Prints the tuned settings and, for each combination, each version's regret rate and how much worse than told the
others did. Draws three pictures in outputs/:
  arm_gap_over_time.png   where the gap comes from: regret over time, averaged over the test streams, for one
                          combination (FOCUS), with the hidden friction above;
  arm_gap_by_size.png     when it is large: each version's regret above told's against change size, one panel per
                          noise level, with 95% intervals;
  arm_gap_by_snr.png      the boundary gap against the SNR of the first jump: do the noise levels fall on one curve?
"""
import argparse
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from boundary_free.arm_experiment import CHANGE_SIZES, NOISES, VERSIONS, Results, run_experiment
from boundary_free.arm_stream import arm_schedule

# ---- Things to change and re-run ---------------------------------------------
FOCUS = (0.01, 0.5)   # (speed noise, change size) for the regret-over-time picture
# -------------------------------------------------------------------------------

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
RUNS_FILE = OUTPUTS / "arm_gap_runs.jsonl"
SURFACE, INK, INK_SOFT, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# Told and forgetting only keep their colours from demo 22; the two detectors share self-detected's green, told apart
# by a darker step and a dashed line for GLR.
STYLE = {"told": dict(color="#2a78d6", linestyle="-"), "CUSUM": dict(color="#1baf7a", linestyle="-"),
         "GLR": dict(color="#0c5e41", linestyle=(0, (4, 2))), "forgetting only": dict(color="#eb6834", linestyle=(0, (1, 1.5)))}
MARKERS = {"CUSUM": "o", "GLR": "s", "forgetting only": "^"}
CM = 100   # metres to centimetres


def main():
    parser = argparse.ArgumentParser(description="The boundary-gap experiment on the arm.")
    parser.add_argument("--redraw", action="store_true", help="only print and draw from the saved runs")
    parser.add_argument("--no-show", action="store_true", help="save the pictures without opening windows")
    args = parser.parse_args()

    results = Results(RUNS_FILE)
    print(f"{len(results.regret)} runs already saved in {RUNS_FILE.name}")
    if args.redraw:
        tuned, cells = run_experiment(results, None)
    else:
        with ProcessPoolExecutor() as pool:
            tuned, cells = run_experiment(results, pool, progress=Progress())
    report(tuned, cells)
    draw_over_time(cells[FOCUS])
    draw_by_size(cells)
    draw_by_snr(cells)
    print(f"\npictures saved to {OUTPUTS}")
    if not args.no_show:
        plt.show()


class Progress:
    """Prints how far along a batch of runs is, every 50 runs, with a rough time left."""

    def __call__(self, done, total):
        if done == 1:
            self.first = time.time()
        if done % 50 == 0 or done == total:
            left = (total - done) * (time.time() - self.first) / max(done - 1, 1)
            print(f"  {done} of {total} runs, about {left / 60:.0f} min left", flush=True)


# ---- Printing -------------------------------------------------------------------------------------------

def report(tuned, cells):
    print("\ntuned settings (forgetting, threshold), chosen on the training streams over every change size")
    print("  speed noise   " + "".join(f"{v:>18s}" for v in VERSIONS))
    for noise in NOISES:
        cells_text = "".join(f"{settings_text(tuned[(noise, v)]):>18s}" for v in VERSIONS)
        print(f"  {1000 * noise:4g} mm/s     {cells_text}")

    for noise in NOISES:
        print(f"\nspeed noise {1000 * noise:g} mm/s: regret rate (cm), mean over the test streams")
        print("  change size    SNR    static     " + "".join(f"{v:>16s}" for v in VERSIONS))
        for size in CHANGE_SIZES:
            c = cells[(noise, size)]
            rates = "".join(f"{CM * c.rates[v].mean():16.4f}" for v in VERSIONS)
            print(f"  {size:8g}   {c.snr:7.1f}  {CM * c.rates['static'].mean():8.4f}   {rates}")
        print("  regret above told (cm): mean [95% interval], median, share of streams told did better, worst stream")
        for size in CHANGE_SIZES:
            for version in ("CUSUM", "GLR", "forgetting only"):
                d = cells[(noise, size)].against_told(version)
                low, high = d.interval()
                print(f"  {size:8g}  {version:<16s} {CM * d.mean:+.4f} [{CM * low:+.4f}, {CM * high:+.4f}]  "
                      f"median {CM * d.median:+.4f}  told better {d.told_better:4.0%}  worst {CM * d.worst:+.4f}")


def settings_text(settings):
    forgetting, threshold = settings
    return f"{forgetting:g}" if threshold is None else f"{forgetting:g}, {threshold:g}"


# ---- Pictures ----------------------------------------------------------------------------------------------

def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_SOFT, labelsize=9)
    ax.xaxis.label.set_color(INK_SOFT)
    ax.yaxis.label.set_color(INK_SOFT)


def titles(fig, title, subtitle):
    """A title and a subtitle wrapped to the figure's width, both in inches from the top so they never overlap."""
    height = fig.get_figheight()
    fig.text(0.07, 1 - 0.18 / height, title, ha="left", va="top", color=INK, fontsize=12.5)
    fig.text(0.07, 1 - 0.48 / height, textwrap.fill(subtitle, int(fig.get_figwidth() * 13)), ha="left", va="top",
             color=INK_SOFT, fontsize=9, linespacing=1.4)


def draw_over_time(c):
    """Regret over time for one combination, averaged over the test streams. Every stream has its changes at the same
    moments, so the average lines up the spikes after each change."""
    schedule = arm_schedule(change_size=c.change_size)
    times = np.arange(len(c.over_time["told"])) * 2.0
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, facecolor=SURFACE,
                                      gridspec_kw={"height_ratios": (0.6, 1.4)})
    t = np.linspace(0, schedule.length, 1000)
    top.plot(t, [schedule.friction(x) for x in t], color=MUTED, linewidth=1.6)
    top.set_ylabel("hidden\nfriction")
    bottom.axhline(0, color=AXIS, linewidth=0.8)
    for version in ("forgetting only", "CUSUM", "told"):
        bottom.plot(times, CM * c.over_time[version], linewidth=2, label=f"{version}: rate {CM * c.rates[version].mean():.4f} cm",
                    **STYLE[version])
    bottom.set_ylabel("regret (cm), average\nover test streams")
    bottom.set_xlabel("time (s)")
    bottom.legend(frameon=False, fontsize=9, labelcolor=INK_SOFT, loc="upper right")
    for ax in (top, bottom):
        for moment in schedule.change_moments():
            ax.axvline(moment, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)))
        style_axes(ax)
    titles(fig, "Where the boundary gap comes from",
           f"Speed noise {1000 * c.noise:g} mm/s, change size {c.change_size:g} (SNR {c.snr:.1f}), "
           f"{len(c.rates['told'])} test streams; dashed lines mark the changes. GLR is left out: it lies on CUSUM. "
           f"Static: rate {CM * c.rates['static'].mean():.4f} cm.")
    fig.subplots_adjust(left=0.1, right=0.97, top=1 - 1.0 / 5.6, bottom=0.1, hspace=0.12)
    fig.savefig(OUTPUTS / "arm_gap_over_time.png", dpi=150, facecolor=SURFACE)


def draw_by_size(cells):
    """Each version's regret above told's against change size, one panel per noise level."""
    fig, axes = plt.subplots(1, len(NOISES), figsize=(12, 4.6), sharey=True, facecolor=SURFACE)
    for ax, noise in zip(axes, NOISES):
        ax.axhline(0, color=AXIS, linewidth=0.8)
        for version in ("forgetting only", "GLR", "CUSUM"):
            comparisons = [cells[(noise, size)].against_told(version) for size in CHANGE_SIZES]
            means = np.array([CM * d.mean for d in comparisons])
            intervals = np.array([[CM * x for x in d.interval()] for d in comparisons])
            ax.errorbar(CHANGE_SIZES, means, yerr=[means - intervals[:, 0], intervals[:, 1] - means], linewidth=1.8,
                        marker=MARKERS[version], markersize=6, capsize=2.5, label=f"{version} − told", **STYLE[version])
        ax.set_xscale("log")
        ax.set_xticks(CHANGE_SIZES, [f"{s:g}" for s in CHANGE_SIZES])
        ax.minorticks_off()
        ax.set_title(f"speed noise {1000 * noise:g} mm/s", color=INK_SOFT, fontsize=10)
        ax.set_xlabel("change size")
        style_axes(ax)
    axes[0].set_ylabel("regret above told (cm)")
    axes[-1].legend(frameon=False, fontsize=9, labelcolor=INK_SOFT, loc="upper left")
    titles(fig, "When is being told worth most?",
           "Each version's regret rate minus told's, averaged over the test streams, with 95% intervals. "
           "The CUSUM and GLR lines are the boundary gap; forgetting only − told is what told gains over no trigger.")
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - 1.25 / 4.6, bottom=0.13, wspace=0.08)
    fig.savefig(OUTPUTS / "arm_gap_by_size.png", dpi=150, facecolor=SURFACE)


def draw_by_snr(cells):
    """The boundary gap (CUSUM − told) against the SNR of the first jump, every combination, one marker per noise
    level. If noise mattered only through how detectable a change is, the points would fall on one curve."""
    fig, ax = plt.subplots(figsize=(7.5, 5.0), facecolor=SURFACE)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    for noise, marker in zip(NOISES, ("o", "s", "^", "D")):
        row = [cells[(noise, size)] for size in CHANGE_SIZES]
        ax.plot([c.snr for c in row], [CM * c.against_told("CUSUM").mean for c in row], color=STYLE["CUSUM"]["color"],
                linewidth=1, marker=marker, markersize=7, markeredgecolor=SURFACE, label=f"{1000 * noise:g} mm/s")
    ax.set_xscale("log")
    ticks = [x for x in (0.25, 0.5, 1, 2, 5, 10, 20, 50) if min(c.snr for c in cells.values()) / 1.5 <= x
             <= max(c.snr for c in cells.values()) * 1.5]
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax.minorticks_off()
    ax.set_xlabel("SNR of the first jump (jump size / reading noise)")
    ax.set_ylabel("boundary gap, CUSUM − told (cm)")
    ax.legend(title="speed noise", frameon=False, fontsize=9, title_fontsize=9, labelcolor=INK_SOFT)
    style_axes(ax)
    titles(fig, "The boundary gap against detectability",
           "Each point is one combination of noise and change size, averaged over the test streams. "
           "At 0 mm/s the SNR uses the reading-noise floor.")
    fig.subplots_adjust(left=0.13, right=0.97, top=1 - 1.15 / 5.0, bottom=0.12)
    fig.savefig(OUTPUTS / "arm_gap_by_snr.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
