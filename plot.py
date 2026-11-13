#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9"]
# ///
"""Figures for the field report, from a results directory written by sweep.sh.

Reads every <label>-summary.jsonl (one bench.py summary per line), groups by
label/workload/concurrency, and draws the median across repetitions with the
min-max spread as a band. Each metric takes its own median, so a TTFT point can
differ slightly from report.sh, which prints the TTFT of the median-throughput run.

Run: uv run plot.py results/record                       # writes results/record/figures/*.png
     uv run plot.py results/record --only '2b' --tag 2b  # same-weights comparison only
"""
import argparse, collections, json, pathlib, re, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

# Eight colour-blind-safe hues in an order where neighbours stay distinct under
# protan/deutan/tritan simulation; marker shape repeats the identity so colour is never alone.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
WORKLOADS = ["chat", "triage"]
TOKS = ("output_tokens_per_s",)


def agg(xs):
    """(median, min, max) of the values that exist; None if a point has no data."""
    xs = [x for x in xs if x is not None]
    return (statistics.median(xs), min(xs), max(xs)) if xs else None


assert agg([3, 1, None, 2]) == (2, 1, 3) and agg([5]) == (5, 5, 5) and agg([None]) is None


def load(results: pathlib.Path):
    """{label: {workload: {concurrency: [summary, ...]}}}"""
    data = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for f in sorted(results.glob("*-summary.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                s = json.loads(line)
                data[s["label"]][s["workload"]][s["concurrency"]].append(s)
    return data


def get(summary, path):
    for k in path:
        summary = summary[k]
    return summary


def panel(ax, data, style, workload, path, log_y):
    ends = collections.defaultdict(list)  # last concurrency -> [(label, y)]
    concs = set()
    for label, (colour, marker) in style.items():
        pts = {c: agg([get(s, path) for s in runs]) for c, runs in data[label].get(workload, {}).items()}
        pts = {c: v for c, v in sorted(pts.items()) if v}
        if not pts:
            continue
        xs = list(pts); concs.update(xs)
        ax.fill_between(xs, [v[1] for v in pts.values()], [v[2] for v in pts.values()],
                        color=colour, alpha=0.18, linewidth=0)
        ax.plot(xs, [v[0] for v in pts.values()], color=colour, marker=marker, linewidth=2,
                markersize=7, markeredgecolor=SURFACE, markeredgewidth=1, label=label)
        ends[xs[-1]].append((label, pts[xs[-1]][0]))
    ax.set_xscale("log", base=2)
    if log_y:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    if concs:
        ax.set_xticks(sorted(concs))
        # blank room on the right for the direct labels
        ax.set_xlim(min(concs) * 0.8, max(concs) * 4.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(which="both", colors=MUTED, labelsize=9, length=0)
    return ends


def direct_labels(fig, ax, ends, gap_pt=11):
    """Label each line at its last point; push labels that share an end apart vertically."""
    fig.canvas.draw()  # scales and limits must be final before measuring
    px = fig.dpi / 72
    for x, items in ends.items():
        placed = []
        for label, y in sorted(items, key=lambda t: t[1]):
            ypx = ax.transData.transform((x, y))[1]
            want = max(ypx, placed[-1] + gap_pt * px) if placed else ypx
            placed.append(want)
            ax.annotate(label, (x, y), xytext=(8, (want - ypx) / px), textcoords="offset points",
                        va="center", fontsize=8, color=INK)


def figure(data, style, rows, title, note, out):
    """rows: [(metric path, y label, log y)]; one column per workload."""
    fig, axes = plt.subplots(len(rows), len(WORKLOADS), figsize=(13, 4.4 * len(rows) + 1.2),
                             squeeze=False, facecolor=SURFACE)
    for r, (path, ylabel, log_y) in enumerate(rows):
        for c, wl in enumerate(WORKLOADS):
            ax = axes[r][c]
            ax.set_facecolor(SURFACE)
            ends = panel(ax, data, style, wl, path, log_y)
            ax.set_title(f"{wl}: {ylabel}", loc="left", fontsize=11, color=INK)
            if r == len(rows) - 1:
                ax.set_xlabel("concurrent requests (log scale)", color=MUTED, fontsize=9)
            direct_labels(fig, ax, ends)
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes.flat:  # a series can be missing from the first panel
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.suptitle(title, x=0.02, ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.02, 1 - 0.42 / fig.get_figheight(), note, fontsize=9, color=MUTED, va="top")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.6 / fig.get_figheight(), 1, 1 - 0.6 / fig.get_figheight()))
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=pathlib.Path, help="directory holding *-summary.jsonl")
    ap.add_argument("--out", type=pathlib.Path, help="output directory (default: <results>/figures)")
    ap.add_argument("--only", default="", help="regex; plot only labels that match")
    ap.add_argument("--tag", default="", help="suffix for file names, e.g. 2b -> throughput-2b.png")
    ap.add_argument("--note", default="", help="extra text for the subtitle, e.g. 'pilot'")
    args = ap.parse_args()

    data = load(args.results)
    if not data:
        raise SystemExit(f"no *-summary.jsonl in {args.results}")
    if len(data) > len(PALETTE):
        raise SystemExit(f"{len(data)} labels, {len(PALETTE)} colours: split the directory")
    # colour belongs to the label, not to its position after filtering
    style = {l: (PALETTE[i], MARKERS[i]) for i, l in enumerate(sorted(data)) if re.search(args.only, l)}
    if not style:
        raise SystemExit(f"--only {args.only!r} matches none of: {', '.join(sorted(data))}")

    reps = {len(runs) for l in style for wl in data[l].values() for runs in wl.values()}
    spread = "one run per point" if reps == {1} else \
        f"median of {min(reps)}-{max(reps)} runs per point, band = min to max".replace(f"{max(reps)}-{max(reps)}", str(max(reps)))
    secs = {s["duration_s"] for l in style for wl in data[l].values() for runs in wl.values() for s in runs}
    note = " · ".join(x for x in (args.note, spread, f"{'/'.join(f'{d:g}' for d in sorted(secs))} s measured, closed loop") if x)

    out = args.out or args.results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"-{args.tag}" if args.tag else ""
    figure(data, style, [(TOKS, "output tokens/s", False)],
           "Throughput vs concurrency", note, out / f"throughput{tag}.png")
    figure(data, style, [(("ttft_ms", "p50"), "time to first token p50, ms (log scale)", True),
                         (("ttft_ms", "p99"), "time to first token p99, ms (log scale)", True)],
           "Time to first token vs concurrency", note, out / f"ttft{tag}.png")


if __name__ == "__main__":
    main()
