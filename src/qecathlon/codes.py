from collections.abc import Iterable, Iterator
from typing import Literal

import sinter
import stim

type SurfaceBasis = Literal["x", "z"]


def gen_rep_tasks(
    distances: Iterable[int] = (3, 5, 7),
    ps: Iterable[float] = (0.02, 0.025, 0.03, 0.035, 0.04, 0.05),
) -> Iterator[sinter.Task]:
    """Circuit-level repetition code memory tasks."""
    for d in distances:
        for p in ps:
            circuit = stim.Circuit.generated(
                "repetition_code:memory",
                rounds=d,
                distance=d,
                after_clifford_depolarization=p,
                after_reset_flip_probability=p,
                before_measure_flip_probability=p,
                #before_round_data_depolarization=p,
            )
            yield sinter.Task(
                circuit=circuit,
                json_metadata={
                    "code": "repetition",
                    "variant": "memory",
                    "d": d,
                    "p": p,
                    "rounds": d,
                },
            )


def gen_surf_tasks(
    distances: Iterable[int] = (3, 5, 7),
    ps: Iterable[float] = (0.001, 0.002, 0.003, 0.005, 0.007, 0.01),
    *,
    rotated: bool = True,
    basis: SurfaceBasis = "z",
) -> Iterator[sinter.Task]:
    """Circuit-level surface code memory tasks (rotated/unrotated, X/Z)."""
    variant = f"{'rotated' if rotated else 'unrotated'}_memory_{basis}"
    code_task = f"surface_code:{variant}"

    for d in distances:
        for p in ps:
            circuit = stim.Circuit.generated(
                code_task,
                rounds=d,
                distance=d,
                after_clifford_depolarization=p,
                after_reset_flip_probability=p,
                before_measure_flip_probability=p,
                #before_round_data_depolarization=p,
            )
            yield sinter.Task(
                circuit=circuit,
                json_metadata={
                    "code": "surface",
                    "variant": variant,
                    "rotated": rotated,
                    "basis": basis,
                    "d": d,
                    "p": p,
                    "rounds": d,
                },
            )
