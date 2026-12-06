from dataclasses import dataclass

import sinter
import stimbposd
import tesseract_decoder as tesseract
from beliefmatching import BeliefMatchingSinterDecoder
from ldpc.sinter_decoders import (
    SinterBeliefFindDecoder,
    SinterBpOsdDecoder,
    SinterLsdDecoder,
)


@dataclass(frozen=True)
class DecoderMeta:
    name: str
    family: str
    is_builtin: bool
    supports_hypergraph: bool = False
    color_code_only: bool = False


def custom_decoders(*, color: bool = False) -> dict[str, sinter.Decoder]:
    """Build custom sinter.Decoder instances not in sinter.BUILT_IN_DECODERS."""
    decoders: dict[str, sinter.Decoder] = {}

    # stimbposd: 'bposd', 'bposd-serial', 'bposd-minsum', 'bposd-serial-minsum',
    #            'bplsd', 'bplsd-serial', 'bplsd-minsum', 'bplsd-serial-minsum'
    decoders.update(stimbposd.sinter_decoders())

    # ldpc fast low-compute presets & BeliefFind
    decoders["belief_find"] = SinterBeliefFindDecoder(
        max_iter=10,
        bp_method="ms",
        ms_scaling_factor=0.625,
        schedule="parallel",
    )
    decoders["bplsd_fast"] = SinterLsdDecoder(
        max_iter=4,
        bp_method="ms",
        ms_scaling_factor=0.625,
        schedule="parallel",
        lsd_order=0,
    )
    decoders["bposd_fast"] = SinterBpOsdDecoder(
        max_iter=10,
        bp_method="ms",
        ms_scaling_factor=0.625,
        schedule="parallel",
        osd_method="osd0",
    )

    # BeliefMatching
    decoders["beliefmatching"] = BeliefMatchingSinterDecoder(max_bp_iters=20)

    # Tesseract (lightweight low-compute preset)
    decoders["tesseract"] = tesseract.TesseractSinterDecoder(
        det_beam=15,
        pqlimit=10_000,
    )

    if color:
        import chromobius
        decoders.update(chromobius.sinter_decoders())

    return decoders


def get_decoder(
    name: str,
    custom_decoders: dict[str, sinter.Decoder] | None = None
) -> sinter.Decoder:
    """Resolve a built-in or custom decoder by name."""
    if name in sinter.BUILT_IN_DECODERS:
        return sinter.BUILT_IN_DECODERS[name]
    custom = (
        custom_decoders
        if custom_decoders is not None
        else custom_decoders(color=True)
    )
    if name in custom:
        return custom[name]
    raise KeyError(f"Unknown decoder: {name!r}")
