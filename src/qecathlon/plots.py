from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sinter

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]


def _load_stats(
    csv_path: str | Path,
    *,
    code: str | None = None,
    p_min: float | None = None,
    p_max: float | None = None,
) -> list[sinter.TaskStats]:
    stats = sinter.read_stats_from_csv_files(str(csv_path))
    if code is not None:
        stats = [s for s in stats if s.json_metadata.get("code") == code]
    if p_min is not None:
        stats = [s for s in stats if s.json_metadata["p"] >= p_min]
    if p_max is not None:
        stats = [s for s in stats if s.json_metadata["p"] <= p_max]
    if not stats:
        raise ValueError(f"No matching stats found in {csv_path}")
    return stats


def _marker_map(names: list[str]) -> dict[str, str]:
    return {name: MARKERS[i % len(MARKERS)] for i, name in enumerate(sorted(set(names)))}


def _finish(fig: plt.Figure, out: str | Path | None, dpi: int = 200) -> plt.Figure:
    if out is not None:
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_ler(
    csv_path: str | Path,
    *,
    code: str | None = None,
    p_min: float | None = None,
    p_max: float | None = None,
    ylog: bool = True,
    out: str | Path | None = None,
) -> plt.Figure:
    stats = _load_stats(csv_path, code=code, p_min=p_min, p_max=p_max)
    distances = sorted({s.json_metadata["d"] for s in stats})
    markers = _marker_map([s.decoder for s in stats])

    fig, axes = plt.subplots(
        1, len(distances), figsize=(5 * len(distances), 4.6),
        sharey=False, squeeze=False, layout="constrained",
    )
    axes = axes[0]

    for ax, d in zip(axes, distances):
        d_stats = [s for s in stats if s.json_metadata["d"] == d]
        sinter.plot_error_rate(
            ax=ax,
            stats=d_stats,
            x_func=lambda s: s.json_metadata["p"],
            group_func=lambda s: s.decoder,
            highlight_max_likelihood_factor=1,
            plot_args_func=lambda _, dec: {
                "marker": markers.get(dec, "o"),
                "markersize": 5,
                "linewidth": 1.6,
            },
        )
        ax.set_xscale("log")
        if ylog:
            ax.set_yscale("log")
        ax.set_title(f"Distance d = {d}")
        ax.set_xlabel("Physical Error Rate (p)")
        ax.grid(True, which="both", alpha=0.3)

    axes[0].set_ylabel("Logical Error Rate per Shot")
    axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    return _finish(fig, out)


def plot_ratio(
    csv_path: str | Path,
    *,
    ref: str = "pymatching",
    code: str | None = None,
    p_min: float | None = None,
    p_max: float | None = None,
    out: str | Path | None = None,
) -> plt.Figure:
    stats = _load_stats(csv_path, code=code, p_min=p_min, p_max=p_max)
    distances = sorted({s.json_metadata["d"] for s in stats})
    decoders = sorted({s.decoder for s in stats})
    markers = _marker_map(decoders)

    fig, axes = plt.subplots(
        1, len(distances), figsize=(5 * len(distances), 4.6),
        sharey=False, squeeze=False, layout="constrained",
    )
    axes = axes[0]

    for ax, d in zip(axes, distances):
        d_stats = [s for s in stats if s.json_metadata["d"] == d]
        ref_ler = {
            s.json_metadata["p"]: s.errors / s.shots
            for s in d_stats
            if s.decoder == ref and s.shots > 0 and s.errors > 0
        }
        for dec in decoders:
            pts = sorted(
                (s.json_metadata["p"], (s.errors / s.shots) / ref_ler[s.json_metadata["p"]])
                for s in d_stats
                if s.decoder == dec and s.shots > 0 and s.json_metadata["p"] in ref_ler
            )
            if pts:
                ps, ratios = zip(*pts)
                ax.plot(ps, ratios, marker=markers[dec], markersize=5, linewidth=1.6, label=dec)

        ax.axhline(1.0, ls="--", color="black", alpha=0.5)
        ax.set_xscale("log")
        ax.set_title(f"Distance d = {d}")
        ax.set_xlabel("Physical Error Rate (p)")
        ax.grid(True, which="both", alpha=0.3)

    axes[0].set_ylabel(f"LER / LER({ref})")
    axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    return _finish(fig, out)


def plot_pareto(
    csv_path: str | Path | None = None,
    *,
    results: list[dict] | None = None,
    d: int = 7,
    p: float = 0.025,
    code: str | None = None,
    ylog: bool = False,
    out: str | Path | None = None,
) -> plt.Figure:
    """Plot speed vs. accuracy Pareto frontier from either a sinter CSV or bench_speed()."""
    if results is not None:
        points = [
            (r["decoder"], r["shots_per_sec"], r["ler"])
            for r in results
            if r["shots"] > 0 and (not ylog or r["ler"] > 0)
        ]
    elif csv_path is not None:
        stats = _load_stats(csv_path, code=code)
        slice_stats = [
            s for s in stats
            if s.json_metadata["d"] == d and np.isclose(s.json_metadata["p"], p)
        ]
        if not slice_stats:
            raise ValueError(f"No stats for d={d}, p={p} in {csv_path}")

        agg: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0])
        for s in slice_stats:
            agg[s.decoder][0] += s.shots
            agg[s.decoder][1] += s.errors
            agg[s.decoder][2] += s.seconds

        points = [
            (dec, shots / max(secs, 1e-9), errors / shots)
            for dec, (shots, errors, secs) in agg.items()
            if shots > 0 and (not ylog or errors > 0)
        ]
    else:
        raise ValueError("Provide either csv_path or results.")

    points.sort(key=lambda x: (-x[1], x[2]))

    pareto = []
    best_ler = float("inf")
    for name, speed, ler in points:
        if ler < best_ler:
            pareto.append((name, speed, ler))
            best_ler = ler

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")

    xs = [np.log10(pt[1]) for pt in points]
    ys = [np.log10(pt[2]) if ylog else pt[2] for pt in points]
    x_span = max(max(xs) - min(xs), 1e-9)
    y_span = max(max(ys) - min(ys), 1e-9)
    placed: list[tuple[float, float]] = []

    for (name, speed, ler), xn, yn in zip(points, xs, ys):
        ax.scatter(speed, ler, s=90, zorder=3)
        near = sum(abs(xn - px) / x_span < 0.14 and abs(yn - py) / y_span < 0.06 for px, py in placed)
        offset = (6, 5) if near % 2 == 0 else (6, -11)
        ax.annotate(name, (speed, ler), textcoords="offset points", xytext=offset, fontsize=9)
        placed.append((xn, yn))

    if len(pareto) > 1:
        ax.plot(
            [pt[1] for pt in pareto],
            [pt[2] for pt in pareto],
            "--", color="crimson", alpha=0.7, linewidth=1.8, label="Pareto Frontier", zorder=2,
        )
        ax.legend(loc="best")

    ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    ax.margins(x=0.18, y=0.12)
    ax.set_xlabel("Throughput (Shots / Second)  →  Faster", fontsize=11)
    ax.set_ylabel("Logical Error Rate (LER)  →  More Accurate (Lower)", fontsize=11)
    ax.set_title(f"Decoder Speed vs. Accuracy Pareto Plot (d = {d}, p = {p})")
    ax.grid(True, which="both", alpha=0.3)
    return _finish(fig, out)
