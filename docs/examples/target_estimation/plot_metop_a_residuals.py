"""Compare residuals across beam passes saved by reproduce_metop_a_pass.py."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Metop-A output directory containing beam_*.csv files")
    parser.add_argument("--reference", choices=("orbit", "fit"), default="orbit")
    parser.add_argument("--min-snr", type=float, default=2.0, help="Minimum linear pulse SNR")
    parser.add_argument("--output", type=Path, help="Output PNG path")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    range_reference = f"{args.reference}_range_m"
    rate_reference = f"{args.reference}_velocity_mps"
    tracks = defaultdict(list)
    for path in sorted(args.results.rglob("beam_*.csv")):
        rows = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
        if not {range_reference, rate_reference}.issubset(rows.dtype.names or ()):
            print(f"Skipping {path} because it has no {args.reference} reference", file=sys.stderr)
            continue
        good = (rows["snr"] > args.min_snr) & (rows["gate_edge"] == 0)
        ranges = (rows["phase_range_m"] - rows[range_reference])[good]
        rates = (rows["velocity_mps"] - rows[rate_reference])[good]
        ranges = ranges[np.isfinite(ranges)]
        rates = rates[np.isfinite(rates)]
        if ranges.size or rates.size:
            tracks[path.parent].append((path.stem.removeprefix("beam_"), ranges, rates))
    if not tracks:
        parser.error(f"No usable {args.reference} residuals found in {args.results}")

    pass_count = sum(len(passes) for passes in tracks.values())
    fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.39 * pass_count), 6), sharex=True, layout="constrained")
    reference = "UCAR precise orbit" if args.reference == "orbit" else "joint trajectory fit"
    fig.suptitle(f"Metop-A beam passes | radar minus {reference}")
    axes[0].set_ylabel("Phase-transition range (m)")
    axes[1].set_ylabel("GMF range-rate (m/s)")
    for axis in axes:
        axis.axhline(0, color="0.5", linewidth=0.8, linestyle="--")

    beam_positions, beam_labels = [], []
    track_positions, track_labels = [], []
    position = 0
    for directory, passes in tracks.items():
        track_positions.append(position + (len(passes) - 1) / 2)
        relative_dir = directory.relative_to(args.results)
        track_labels.append(str(relative_dir) if relative_dir.parts else "Top-level run")
        for beam, ranges, rates in passes:
            beam_positions.append(position)
            beam_labels.append(beam)
            for axis, values in zip(axes, (ranges, rates)):
                if values.size:
                    axis.scatter(np.full(values.size, position), values, s=5, alpha=0.18, color="tab:blue")
                    (median,) = axis.plot(position, np.median(values), "k_", markersize=10, markeredgewidth=2)
            position += 1
        position += 1

    track_axis = axes[0].secondary_xaxis("top")
    track_axis.set_xticks(track_positions, track_labels)
    track_axis.tick_params(length=0)
    axes[1].set_xticks(beam_positions, beam_labels)
    axes[1].set_xlabel("Beam pass")
    axes[0].legend([median], ["Pass median"])

    output = Path(args.output) if args.output else None
    if output:
        fig.savefig(output, dpi=150)
        print(f"Plotted {pass_count} beam passes to {output}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
