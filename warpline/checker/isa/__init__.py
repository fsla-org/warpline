"""THE ARCHITECTURES' INSTRUCTION TABLES: what the kernel model reads of a listing's opcodes, one table an architecture. Every
module of this package that defines `TABLE` is one (`sm_80.py`, `sm_90.py`, `sm_100.py`), and an architecture is added by
writing that module and nothing else: the model (`model.build_kernel`) reads the table of the architecture its listing names
(`cuobjdump`'s `code for sm_90a`), never a branch on an architecture of its own.

A TABLE (`Isa`) states, for the architectures it covers (`architectures`, named as the hardware facts name them: `sm_90`, the
feature suffix dropped):

- `classes`: the opcode table, class -> the opcode prefixes counted in it, the first match winning; every table states the
  same classes, in the same order (`CLASSES`: a manifest's `class/<name>` figures are one set whatever the architecture);
- `access`: base opcode -> (space, kind) of a memory access (`model.MemoryAccess`);
- `no_destination`: the base opcodes whose first operand is a source (a store, a branch, a tensor step);
- `steps`: base opcode -> the KIND of tensor step it is (`sync`, `async`, `mbarrier`: `model.TensorStep`);
- `wait`, `arrive`: the opcode prefixes of the async steps' wait (its `left` read by `wait_left`) and their arrive;
- `barriers`, `trywait`, `spin`: the barrier opcodes, a barrier's try-wait and the opcodes a retry loop around it is made of;
- `step_warps`: the warps that execute a step region's code once a step (a warpgroup's 4: the step rules' figures);
- `group_warps`: base opcode -> the warp instructions one listed step is (a warpgroup MMA's 4, one of each warp's).

`of(arch)` is an architecture's table (`sm_90a`, `sm_90` or None); a listing that names no architecture is read with
`JOINED`, every table's entries together (they never disagree on an opcode: `//tests/checker:test_isa`).
"""
from __future__ import annotations

import importlib
import pkgutil
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace


class IsaError(ValueError):
    """An architecture no table covers, or tables that disagree."""


@dataclass(frozen=True)
class Isa:
    architectures: tuple[str, ...]
    classes: Mapping[str, tuple[str, ...]]
    access: Mapping[str, tuple[str, str]]
    no_destination: frozenset[str]
    steps: Mapping[str, str]
    barriers: tuple[str, ...]
    wait: str | None = None
    arrive: str | None = None
    trywait: str | None = None
    spin: frozenset[str] = frozenset()
    step_warps: int = 4
    group_warps: Mapping[str, int] = field(default_factory=dict)

    def klass(self, opcode: str) -> str:
        """The class an opcode is counted in (`HGMMA.64x16x16.F32.BF16` -> `tensor`), `other` for none. A uniform-datapath
        opcode (`UIADD3`, `ULDC`) has its vector opcode's class."""
        found = next((name for name, prefixes in self.classes.items() if opcode.startswith(prefixes)), "other")
        if found == "other" and opcode.startswith("U") and len(opcode) > 1:
            return self.klass(opcode[1:])
        return found

    def extended(self, architectures: tuple[str, ...], *, classes: Mapping[str, tuple[str, ...]] = {},
                 dropped: tuple[str, ...] = (), access: Mapping[str, tuple[str, str]] = {},
                 no_destination: frozenset[str] = frozenset(), steps: Mapping[str, str] = {},
                 barriers: tuple[str, ...] = (), group_warps: Mapping[str, int] = {}, **rest) -> Isa:
        """This table for other architectures with entries added: each class's new prefixes go first (a longer prefix
        before the shorter one it extends: `STSM` before `STS`); `dropped` opcodes the architectures do not have, taken
        out of every entry."""
        keep = lambda op: op not in dropped                        # noqa: E731
        merged = {name: tuple(p for p in classes.get(name, ()) + prefixes if keep(p))
                  for name, prefixes in self.classes.items()}
        return replace(self, architectures=architectures, classes=merged,
                       access={k: v for k, v in {**self.access, **access}.items() if keep(k)},
                       no_destination=frozenset(o for o in self.no_destination | no_destination if keep(o)),
                       steps={k: v for k, v in {**self.steps, **steps}.items() if keep(k)},
                       barriers=tuple(b for b in self.barriers + barriers if keep(b)),
                       group_warps={k: v for k, v in {**self.group_warps, **group_warps}.items() if keep(k)}, **rest)

    def wait_left(self, operands: str) -> int | None:
        """The groups a wait lets stay in flight (`gsb0, 0x1` -> 1), None where its operands name none."""
        m = re.search(r"gsb0\s*,\s*(0x[0-9a-f]+)", operands)
        return int(m.group(1), 16) if m else None


def _tables() -> dict[str, Isa]:
    found: dict[str, Isa] = {}
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
        table = getattr(importlib.import_module(f"{__name__}.{info.name}"), "TABLE", None)
        for arch in getattr(table, "architectures", ()):
            if arch in found:
                raise IsaError(f"two tables cover {arch}")
            found[arch] = table
    return found


#: architecture (`sm_90`) -> its table
TABLES: dict[str, Isa] = _tables()


def _joined(tables: list[Isa]) -> Isa:
    """Every table's entries together, the oldest architecture's first (its `step_warps`): a listing that names no
    architecture is read with it."""
    distinct = list({id(t): t for t in tables}.values())
    base = distinct[0]
    for t in distinct[1:]:
        base = base.extended(base.architectures, classes={n: tuple(p for p in t.classes[n] if p not in base.classes[n])
                                                         for n in t.classes},
                             access=t.access, no_destination=t.no_destination, steps=t.steps,
                             barriers=tuple(b for b in t.barriers if b not in base.barriers), group_warps=t.group_warps,
                             wait=base.wait or t.wait, arrive=base.arrive or t.arrive, trywait=base.trywait or t.trywait,
                             spin=base.spin | t.spin)
    return replace(base, architectures=())


JOINED: Isa = _joined([TABLES[a] for a in sorted(TABLES, key=lambda a: int(a[3:]))])
#: the classes every table states, in their order (a manifest's `class/<name>` figures)
CLASSES: tuple[str, ...] = tuple(JOINED.classes)


def architecture(arch: str) -> str:
    """The hardware an architecture's name is (`sm_90a` -> `sm_90`: the suffix is a build's)."""
    m = re.fullmatch(r"(sm_\d+)[a-z]?", arch)
    if m is None:
        raise IsaError(f"{arch!r} names no architecture (sm_XY)")
    return m.group(1)


def of(arch: str | None) -> Isa:
    """An architecture's table (`sm_100a`, `sm_100`), or `JOINED` for None; an architecture no table covers is refused."""
    if arch is None:
        return JOINED
    name = architecture(arch)
    if name not in TABLES:
        raise IsaError(f"no instruction table covers {name} (warpline/checker/isa/: {', '.join(sorted(TABLES))})")
    return TABLES[name]
