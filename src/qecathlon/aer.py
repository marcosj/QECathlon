import time
from collections.abc import Sequence

import numpy as np
import stim
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, pauli_error

from qecathlon.decoders import custom_decoders, get_decoder


def gen_rep_code(d: int, r: int) -> QuantumCircuit:
    data = QuantumRegister(d, "data")
    ancillae = QuantumRegister(d - 1, "anc")
    readout = ClassicalRegister(d, "readout")
    syndromes = [ClassicalRegister(d - 1, f"syn_{rnd}") for rnd in range(r)]

    qc = QuantumCircuit(data, ancillae, *syndromes, readout)
    for rnd in range(r):
        for i in range(d - 1):
            qc.cx(data[i], ancillae[i])
        for i in range(d - 1):
            qc.cx(data[i + 1], ancillae[i])

        qc.barrier()
        qc.id(data)
        qc.measure(ancillae, syndromes[rnd])
        qc.reset(ancillae)
        qc.barrier()

    qc.measure(data, readout)
    return qc


def gen_noise(p_gate1: float, p_gate2: float, p_reset: float, p_meas: float, p_idle_meas: float) -> NoiseModel:
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(p_gate1, 1), ["x"])
    noise.add_all_qubit_quantum_error(depolarizing_error(p_gate2, 2), ["cx"])
    noise.add_all_qubit_quantum_error(pauli_error([("X", p_reset), ("I", 1 - p_reset)]), ["reset"])
    noise.add_all_qubit_quantum_error(pauli_error([("X", p_meas), ("I", 1 - p_meas)]), ["measure"])
    noise.add_all_qubit_quantum_error(depolarizing_error(p_idle_meas, 1), ["id"])
    return noise


def gen_syndromes(d: int, r: int, p: float, shots: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rc = gen_rep_code(d, r)
    noise = gen_noise(p / 10, p, 2 * p, 5 * p, 2 * p)  # SI1000

    sim = AerSimulator(method="stabilizer", noise_model=noise)
    # Run rc directly (no transpile) so qc.id(data) isn't stripped
    isa = transpile(rc, sim, optimization_level=0)
    assert "id" in isa.count_ops()
    res = sim.run(isa, shots=shots, memory=True, seed_simulator=seed).result()
    mem = res.get_memory()

    raw_syn = np.empty((shots, r, d - 1), dtype=np.uint8)
    final_data = np.empty((shots, d), dtype=np.uint8)
    for s_idx, row in enumerate(mem):
        regs = row.split(" ")[::-1]  # [syn_0, ..., syn_{r-1}, readout]
        for rnd in range(r):
            raw_syn[s_idx, rnd] = [int(b) for b in regs[rnd][::-1]]
        final_data[s_idx] = [int(b) for b in regs[r][::-1]]

    return raw_syn, final_data


def to_dets(raw_syndromes: np.ndarray, final_data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert Qiskit raw syndromes + final data into detection events and logical flips."""
    shots = raw_syndromes.shape[0]
    final_syn = (final_data[:, :-1] ^ final_data[:, 1:]).astype(np.uint8)
    all_syn = np.concatenate([raw_syndromes, final_syn[:, None, :]], axis=1)

    det_events = np.empty_like(all_syn, dtype=np.uint8)
    det_events[:, 0, :] = all_syn[:, 0, :]
    det_events[:, 1:, :] = all_syn[:, 1:, :] ^ all_syn[:, :-1, :]

    return det_events.reshape(shots, -1), final_data[:, 0].astype(np.uint8)


def gen_rep_dem(d: int, r: int, p: float) -> stim.DetectorErrorModel:
    """Build the matching SI1000 Stim DEM aligned with gen_rep_code() + to_dets()."""
    c = stim.Circuit()
    data = list(range(d))
    anc = list(range(d, 2 * d - 1))
    m = d - 1

    for rnd in range(r):
        for i in range(m):
            c.append("CX", [data[i], anc[i]])
            c.append("DEPOLARIZE2", [data[i], anc[i]], p)
        for i in range(m):
            c.append("CX", [data[i + 1], anc[i]])
            c.append("DEPOLARIZE2", [data[i + 1], anc[i]], p)
        c.append("DEPOLARIZE1", data, 2 * p)
        c.append("X_ERROR", anc, 5 * p)
        c.append("M", anc)
        for i in range(m):
            targets = [stim.target_rec(-m + i)] if rnd == 0 else [stim.target_rec(-m + i), stim.target_rec(-2 * m + i)]
            c.append("DETECTOR", targets)
        c.append("R", anc)
        c.append("X_ERROR", anc, 2 * p)

    c.append("X_ERROR", data, 5 * p)
    c.append("M", data)
    for i in range(m):
        c.append("DETECTOR", [stim.target_rec(-d + i), stim.target_rec(-d + i + 1), stim.target_rec(-d - m + i)])
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-d)], 0)

    return c.detector_error_model(decompose_errors=True)


def bench_aer(
    d: int = 7,
    r: int = 7,
    p: float = 0.01,
    shots: int = 10_000,
    decoders: Sequence[str] = ("pymatching", "fusion_blossom", "bplsd-serial-minsum"),
) -> list[dict]:
    raw_syn, final_data = gen_syndromes(d, r, p, shots)
    dets, obs = to_dets(raw_syn, final_data)
    dets_packed = np.packbits(dets, axis=1, bitorder="little")
    obs_packed = np.packbits(obs[:, None], axis=1, bitorder="little")
    dem = gen_rep_dem(d, r, p)
    custom = custom_decoders()

    results = []
    for name in decoders:
        compiled = get_decoder(name, custom).compile_decoder_for_dem(dem=dem)
        compiled.decode_shots_bit_packed(bit_packed_detection_event_data=dets_packed[: min(64, shots)])

        t0 = time.perf_counter()
        preds = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=dets_packed)
        dt = time.perf_counter() - t0

        errors = int(np.count_nonzero(np.any(preds != obs_packed, axis=1)))
        results.append({
            "decoder": name,
            "shots": shots,
            "errors": errors,
            "ler": errors / shots,
            "shots_per_sec": shots / max(dt, 1e-9),
            "us_per_shot": (dt / shots) * 1e6,
        })
        print(f"{name:22s} | {shots / dt:10,.0f} shots/s | {(dt / shots) * 1e6:7.2f} us/shot | LER={errors / shots:.4f}")
    return results
