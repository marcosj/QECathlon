import pytest

pytest.importorskip("qiskit_aer")

from qiskit import transpile
from qiskit_aer import AerSimulator

from qecathlon.aer import bench_aer, gen_rep_code, gen_rep_dem, gen_syndromes, to_dets


def test_aer_id_preserved_and_dem_aligned():
    d, r, shots = 3, 2, 50
    rc = gen_rep_code(d, r)
    sim = AerSimulator(method="stabilizer")
    isa = transpile(rc, sim, optimization_level=0)
    assert isa.count_ops().get("id", 0) == d * r

    raw_syn, final_data = gen_syndromes(d=d, r=r, p=0.01, shots=shots, seed=42)
    assert raw_syn.shape == (shots, r, d - 1)
    assert final_data.shape == (shots, d)

    dets, obs = to_dets(raw_syn, final_data)
    dem = gen_rep_dem(d=d, r=r, p=0.01)
    assert dets.shape == (shots, dem.num_detectors)
    assert obs.shape == (shots,)
    assert dem.num_observables == 1


def test_bench_aer_smoke():
    res = bench_aer(d=3, r=2, p=0.02, shots=500)
    assert len(res) == 3
    assert all(r["shots"] == 500 and r["shots_per_sec"] > 0 for r in res)
