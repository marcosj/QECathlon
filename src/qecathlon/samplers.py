import time

import numpy as np
import sinter
import stim

from qecathlon.codes import gen_rep_tasks
from qecathlon.decoders import custom_decoders, get_decoder

DEFAULT_DECODERS = [
    "pymatching",
    "pymatching-correlated",
    "fusion_blossom",
    "hypergraph_union_find",
    "mw_parity_factor",
    "beliefmatching",
    "belief_find",
    "bplsd_fast",
    "bposd_fast",
    "bplsd-serial-minsum",
    "tesseract",
]


def run_bench(
    tasks=None,
    decoders: list[str] = DEFAULT_DECODERS,
    *,
    workers: int = 4,
    max_shots: int = 32_000,
    max_errors: int = 200,
    out: str = "rep_bench.csv",
) -> list[sinter.TaskStats]:
    """Run parallel Monte Carlo sampling via sinter."""
    samples = sinter.collect(
        num_workers=workers,
        max_shots=max_shots,
        max_errors=max_errors,
        tasks=tasks if tasks is not None else gen_rep_tasks(),
        decoders=decoders,
        custom_decoders=custom_decoders(),
        print_progress=True,
        save_resume_filepath=out,
    )

    print(f"\n{sinter.CSV_HEADER}")
    for s in samples:
        print(s.to_csv_line())
    return samples


def bench_speed(
    circuit: stim.Circuit,
    decoders: list[str] = DEFAULT_DECODERS,
    *,
    shots: int = 50_000,
    decompose: bool = True,
) -> list[dict]:
    """Measure pure batch decoding speed (excluding sampling & compilation)."""
    dem = circuit.detector_error_model(decompose_errors=decompose)
    dets_packed, obs_packed = circuit.compile_detector_sampler().sample(
        shots=shots, separate_observables=True, bit_packed=True
    )
    custom = custom_decoders()
    warmup_n = min(64, shots)

    results = []
    for name in decoders:
        try:
            compiled = get_decoder(name, custom).compile_decoder_for_dem(dem=dem)
        except NotImplementedError:
            if name == "beliefmatching":
                from beliefmatching import BeliefMatching
                dets_bool = np.unpackbits(dets_packed, axis=1, bitorder="little")[:, :dem.num_detectors]
                obs_bool = np.unpackbits(obs_packed, axis=1, bitorder="little")[:, :dem.num_observables]
                bm = BeliefMatching(dem, max_bp_iters=20)
                bm.decode_batch(dets_bool[:warmup_n])
                t0 = time.perf_counter()
                preds_bool = bm.decode_batch(dets_bool)
                dt = time.perf_counter() - t0
                errors = int(np.count_nonzero(np.any(preds_bool != obs_bool, axis=1)))
                results.append({
                    "decoder": name,
                    "shots": shots,
                    "errors": errors,
                    "seconds": dt,
                    "shots_per_sec": shots / max(dt, 1e-9),
                    "us_per_shot": (dt / shots) * 1e6,
                    "ler": errors / shots,
                })
            else:
                print(f"[skip] {name}: compile_decoder_for_dem not implemented")
            continue

        compiled.decode_shots_bit_packed(bit_packed_detection_event_data=dets_packed[:warmup_n])

        t0 = time.perf_counter()
        preds = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=dets_packed)
        dt = time.perf_counter() - t0

        errors = int(np.count_nonzero(np.any(preds != obs_packed, axis=1)))
        results.append({
            "decoder": name,
            "shots": shots,
            "errors": errors,
            "seconds": dt,
            "shots_per_sec": shots / max(dt, 1e-9),
            "us_per_shot": (dt / shots) * 1e6,
            "ler": errors / shots,
        })

    return results
