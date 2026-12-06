import matplotlib
import pytest
import sinter

from qecathlon.__main__ import main
from qecathlon.codes import gen_rep_tasks, gen_surf_tasks
from qecathlon.decoders import custom_decoders, get_decoder
from qecathlon.plots import plot_ler, plot_pareto, plot_ratio
from qecathlon.samplers import bench_speed, run_bench

matplotlib.use("Agg")


def test_task_generators():
    rep = list(gen_rep_tasks(distances=(3,), ps=(0.02,)))
    assert len(rep) == 1
    assert rep[0].json_metadata["code"] == "repetition"
    assert rep[0].json_metadata["d"] == 3

    surf = list(gen_surf_tasks(distances=(3,), ps=(0.005,), rotated=False, basis="x"))
    assert len(surf) == 1
    assert surf[0].json_metadata["code"] == "surface"
    assert surf[0].json_metadata["rotated"] is False
    assert surf[0].json_metadata["basis"] == "x"


def test_decoder_registry():
    custom = custom_decoders()
    assert "tesseract" in custom
    assert isinstance(get_decoder("pymatching"), sinter.Decoder)
    assert isinstance(get_decoder("pymatching-correlated"), sinter.Decoder)
    tess = get_decoder("tesseract", custom)
    assert callable(getattr(tess, "compile_decoder_for_dem", None))

    with pytest.raises(KeyError):
        get_decoder("not_a_real_decoder", custom)


def test_bench_speed_and_pareto_edge_case(tmp_path):
    task = next(gen_rep_tasks(distances=(3,), ps=(0.03,)))
    res = bench_speed(
        task.circuit,
        decoders=("pymatching", "tesseract", "bplsd-serial-minsum", "beliefmatching"),
        shots=200,
    )
    assert len(res) == 4
    for r in res:
        assert r["shots"] == 200
        assert r["shots_per_sec"] > 0
        assert 0.0 <= r["ler"] <= 1.0

    # Also verifies single-point Pareto (no empty-legend warning)
    out = tmp_path / "pareto.svg"
    plot_pareto(results=res[:1], d=3, p=0.03, out=out)
    assert out.exists() and out.stat().st_size > 0


def test_run_bench_and_plots(tmp_path):
    csv_path = tmp_path / "bench.csv"
    tasks = list(gen_rep_tasks(distances=(3,), ps=(0.02, 0.04)))
    stats = run_bench(
        tasks,
        decoders=("pymatching", "fusion_blossom"),
        workers=1,
        max_shots=400,
        max_errors=30,
        out=str(csv_path),
    )
    assert csv_path.exists()
    assert len(stats) == 4

    ler_out = tmp_path / "ler.svg"
    ratio_out = tmp_path / "ratio.svg"
    plot_ler(csv_path, code="repetition", out=ler_out)
    plot_ratio(csv_path, code="repetition", out=ratio_out)
    assert ler_out.exists() and ler_out.stat().st_size > 0
    assert ratio_out.exists() and ratio_out.stat().st_size > 0


def test_cli_smoke(tmp_path):
    main([
        "--code", "repetition",
        "-d", "3",
        "--p", "0.02",
        "--shots", "300",
        "--speed-shots", "300",
        "--workers", "1",
        "--decoders", "pymatching",
        "--out-dir", str(tmp_path),
    ])
    assert (tmp_path / "bench_repetition.csv").exists()
    assert (tmp_path / "pareto_repetition.png").exists()
