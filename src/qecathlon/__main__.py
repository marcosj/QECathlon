import argparse
from pathlib import Path

from qecathlon.codes import gen_rep_tasks, gen_surf_tasks
from qecathlon.plots import plot_ler, plot_pareto, plot_ratio
from qecathlon.samplers import DEFAULT_DECODERS, bench_speed, run_bench

CODE_DEFAULTS = {
    "repetition": {
        "distances": [3, 5, 7],
        "ps": [0.02, 0.025, 0.03, 0.035, 0.04, 0.05],
        "pareto_d": 7,
        "pareto_p": 0.025,
    },
    "surface": {
        "distances": [3, 5, 7],
        "ps": [0.004, 0.005, 0.006, 0.008, 0.01],
        "pareto_d": 5,
        "pareto_p": 0.005,
    },
}


def _build_tasks(code: str, distances: list[int], ps: list[float], rotated: bool, basis: str):
    if code == "repetition":
        return list(gen_rep_tasks(distances=distances, ps=ps))
    return list(gen_surf_tasks(distances=distances, ps=ps, rotated=rotated, basis=basis))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="qecathlon", description="QEC Decoder Olympics")
    parser.add_argument("--code", choices=["repetition", "surface"], default="repetition")
    parser.add_argument("--distance", "-d", type=int, nargs="+", help="Code distance(s)")
    parser.add_argument("--p", type=float, nargs="+", help="Physical error rate(s)")
    parser.add_argument("--basis", choices=["x", "z"], default="z", help="Surface code basis")
    parser.add_argument("--unrotated", action="store_true", help="Use unrotated surface code")
    parser.add_argument("--decoders", nargs="+", default=DEFAULT_DECODERS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shots", type=int, default=32_000, help="Max shots per sinter task")
    parser.add_argument("--speed-shots", type=int, default=50_000, help="Shots for pure speed bench")
    parser.add_argument("--max-errors", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--fmt", choices=["png", "svg", "pdf"], default="png")
    parser.add_argument("--csv", type=Path, help="CSV path (resume or --plot-only)")
    parser.add_argument("--plot-only", action="store_true", help="Skip sampling and plot from --csv")
    parser.add_argument("--skip-speed", action="store_true", help="Skip pure-decoding Pareto bench")
    parser.add_argument("--aer", action="store_true", help="Run Qiskit Aer SI1000 test")
    args = parser.parse_args(argv)

    cfg = CODE_DEFAULTS[args.code]
    distances = args.distance or cfg["distances"]
    ps = args.p or cfg["ps"]
    pareto_d = distances[-1] if args.distance else cfg["pareto_d"]
    pareto_p = ps[0] if (args.p and len(ps) == 1) else cfg["pareto_p"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.csv or (args.out_dir / f"bench_{args.code}.csv")

    if args.aer:
        from qecathlon.aer import bench_aer

        results = bench_aer(d=pareto_d, r=pareto_d, p=args.p[0] if args.p else 0.005, shots=args.shots)
        plot_pareto(
            results=results, d=pareto_d, p=args.p[0] if args.p else 0.005,
            out=args.out_dir / f"pareto_{args.code}_aer.{args.fmt}",
        )
        return

    if not args.plot_only:
        tasks = _build_tasks(args.code, distances, ps, not args.unrotated, args.basis)
        run_bench(
            tasks,
            decoders=args.decoders,
            workers=args.workers,
            max_shots=args.shots,
            max_errors=args.max_errors,
            out=str(csv_path),
        )

    if len(ps) > 1:
        plot_ler(csv_path, code=args.code, out=args.out_dir / f"ler_{args.code}.{args.fmt}")
        plot_ratio(csv_path, code=args.code, out=args.out_dir / f"ratio_{args.code}.{args.fmt}")

    if not args.skip_speed and not args.plot_only:
        pareto_task = _build_tasks(args.code, [pareto_d], [pareto_p], not args.unrotated, args.basis)[0]
        speed_res = bench_speed(pareto_task.circuit, decoders=args.decoders, shots=args.speed_shots)
        print(f"\nPure batch decoding speed ({args.code}, d={pareto_d}, p={pareto_p}, shots={args.speed_shots}):")
        for r in sorted(speed_res, key=lambda x: -x["shots_per_sec"]):
            print(f"  {r['decoder']:22s} | {r['shots_per_sec']:10,.0f} shots/s | {r['us_per_shot']:7.2f} us/shot | LER={r['ler']:.4f}")
        plot_pareto(
            results=speed_res, d=pareto_d, p=pareto_p,
            out=args.out_dir / f"pareto_{args.code}.{args.fmt}",
        )
    elif csv_path.exists():
        plot_pareto(
            csv_path, d=pareto_d, p=pareto_p, code=args.code,
            out=args.out_dir / f"pareto_{args.code}.{args.fmt}",
        )


if __name__ == "__main__":
    main()
