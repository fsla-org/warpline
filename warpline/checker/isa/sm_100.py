"""The instruction table of Blackwell, `sm_100`: Hopper's without the warpgroup MMA (`wgmma` is `sm_90a`'s alone), and the
fifth-generation tensor step (`tcgen05.mma`: `UTCHMMA` f16 and tf32, `UTCIMMA` i8, `UTCQMMA` f8f6f4 and mxf8f6f4, `UTCOMMA`
mxf4; `.2CTA` where a CTA pair issues it), issued by one thread with its accumulator in TENSOR MEMORY and completed by a commit
to a barrier (`tcgen05.commit`: `UTCBAR`), so its kind is `mbarrier`; tensor memory's loads and stores (`tcgen05.ld`,
`tcgen05.st`: `LDTM`, `STTM`, `.xN` the 32-bit columns a lane), its copy from shared memory and its shift (`UTCCP`,
`UTCSHIFT`), and its allocation (`UTCATOMSWS`, `UVIRTCOUNT`). The listed opcodes are the pinned toolkit's (13.5) for
`sm_100a`; a step's shape is its instruction descriptor's (`idesc[UR5]`), a register, so the model reads none."""
from . import Isa
from .sm_90 import TABLE as HOPPER

_STEPS = ("UTCHMMA", "UTCIMMA", "UTCQMMA", "UTCOMMA")

TABLE: Isa = HOPPER.extended(
    ("sm_100",),
    dropped=("HGMMA", "IGMMA", "QGMMA", "BGMMA", "WARPGROUP"),
    classes={
        "tensor": _STEPS,
        "tensor memory": ("LDTM", "STTM"),
        "control": ("UTCBAR", "UTCATOMSWS", "UVIRTCOUNT"),
        "integer/address": ("LDCU",),
    },
    access={"LDTM": ("tensor", "load"), "STTM": ("tensor", "store"), "UTCCP": ("shared", "async")},
    no_destination=frozenset({*_STEPS, "UTCBAR", "STTM", "UTCCP", "UTCSHIFT"}),
    steps={op: "mbarrier" for op in _STEPS},
    barriers=("UTCBAR",),
    group_warps={op: 1 for op in _STEPS},
    wait=None,
    arrive=None,
    step_warps=1,
)
