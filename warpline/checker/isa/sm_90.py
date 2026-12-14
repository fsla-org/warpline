"""The instruction table of Hopper, `sm_90`: Ampere's, and the warpgroup MMA (`wgmma`: `HGMMA`, `IGMMA`, `QGMMA`, `BGMMA`,
committed in groups and waited on with `WARPGROUP.DEPBAR`), the transaction barrier (`SYNCS`), the bulk and tensor-map copies
(`UBLKCP`, `UBLKRED`, `UTMALDG`, `UTMASTG`, `UTMAREDG`, `UTMACP`), the matrix store (`STSM`), the register reallocation
(`SETMAXREG`) and the global reduction as 13.5 spells it (`REDG`, Ampere's `RED`)."""
from . import Isa
from .sm_80 import TABLE as AMPERE

_TRYWAIT = "SYNCS.PHASECHK.TRANS64.TRYWAIT"
_COPIES = ("UBLKCP", "UBLKRED", "UTMALDG", "UTMASTG", "UTMAREDG", "UTMACP")

TABLE: Isa = AMPERE.extended(
    ("sm_90",),
    classes={
        "tensor": ("HGMMA", "IGMMA", "QGMMA", "BGMMA"),
        "shared store": ("STSM",),
        "control": ("WARPGROUP", "SETMAXREG"),
        "global": ("UBLKCP", "UBLKRED", "UTMA"),
        "select/compare": ("VIMNMX",),
        "integer/address": ("VIADD",),
    },
    access={"REDG": ("global", "atomic"), **{op: ("global", "async") for op in _COPIES}},
    no_destination=frozenset({"STSM", "HGMMA", "IGMMA", "QGMMA", "BGMMA", "WARPGROUP", "SETMAXREG", *_COPIES}),
    steps={"HGMMA": "async", "IGMMA": "async", "QGMMA": "async", "BGMMA": "async"},
    barriers=("SYNCS",),
    group_warps={"HGMMA": 4, "IGMMA": 4, "QGMMA": 4, "BGMMA": 4},
    wait="WARPGROUP.DEPBAR",
    arrive="WARPGROUP.ARRIVE",
    trywait=_TRYWAIT,
    # the opcodes a barrier's retry loop is made of: the integer move that forms the barrier's address, the try-wait, the
    # toolkit's sleep, the retry's probe and the branch back (toolkit 13.5 puts the try-wait in a block of its own)
    spin=frozenset({"IMAD.U32", "IMAD.MOV.U32", "MOV", _TRYWAIT, "NANOSLEEP.SYNCS", "SYNCS.PHASECHK.TRANS64", "BRA"}),
)
