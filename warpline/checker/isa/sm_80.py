"""The instruction table of Ampere, `sm_80` and `sm_86`: the warp-level MMA (`mma.sync`: `HMMA`, `IMMA`, `DMMA`), the
asynchronous copy into shared memory (`cp.async`: `LDGSTS`, committed by `LDGDEPBAR`) and the generic instructions every
later table keeps."""
from . import Isa

TABLE = Isa(
    architectures=("sm_80", "sm_86"),
    classes={
        "tensor": ("HMMA", "IMMA", "DMMA"),
        "tensor memory": (),
        "shared load": ("LDSM", "LDS"),
        "shared store": ("STS",),
        "shared atomic": ("ATOMS",),
        "control": ("BRA", "BSSY", "BSYNC", "BAR", "WARPSYNC", "EXIT", "CALL", "RET", "NOP", "DEPBAR", "YIELD", "LDGDEPBAR"),
        "shuffle": ("SHFL", "REDUX", "MATCH"),
        "global": ("LDGSTS", "LDG", "STG", "RED", "ATOMG", "ATOM"),
        "pack": ("PRMT", "F2FP"),
        "conversion unit": ("F2I", "I2F", "F2F", "MUFU"),
        "float": ("FFMA", "FMUL", "FADD", "FMNMX", "HFMA2", "HMUL2", "HADD2", "HMNMX2"),
        "select/compare": ("SEL", "FSEL", "ISETP", "FSETP", "HSETP2", "PLOP3", "VOTE"),
        "integer/address": ("IMAD", "IADD3", "LEA", "LOP3", "SHF", "IMNMX", "IABS", "MOV", "S2R", "CS2R", "POPC", "FLO",
                            "LDC", "S2UR", "R2UR"),
    },
    access={
        "LDS": ("shared", "load"), "LDSM": ("shared", "load"), "STS": ("shared", "store"), "ATOMS": ("shared", "atomic"),
        "LDG": ("global", "load"), "STG": ("global", "store"), "ATOMG": ("global", "atomic"), "RED": ("global", "atomic"),
        "LDL": ("local", "load"), "STL": ("local", "store"), "LD": ("generic", "load"), "ST": ("generic", "store"),
        "ATOM": ("generic", "atomic"), "LDGSTS": ("global", "async"),
    },
    no_destination=frozenset({"ST", "STG", "STS", "STL", "RED", "BRA", "BSSY", "BSYNC", "BREAK", "CALL", "EXIT", "RET",
                              "NOP", "BAR", "WARPSYNC", "MEMBAR", "FENCE", "DEPBAR", "LDGDEPBAR", "LDGSTS", "JMP", "YIELD"}),
    steps={"HMMA": "sync", "IMMA": "sync", "DMMA": "sync"},
    barriers=("BAR", "MEMBAR"),
)
