# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Point slot inputs at one expert of their tables, chosen on device (llm.moe_pool_rebase)."""

# mypy: disable-error-code="attr-defined, index, arg-type, call-overload, type-var, misc"

from pathlib import Path

from axelera.compiler.alto import script as A
from axelera.compiler.alto.axol import intrinsic_registry
from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument, FunctionArgumentType
from axelera.compiler.alto.compiler.op_registry import Arg, ScriptOp, register_op
from axelera.config import HardwareGeneration
import numpy as np
from tvm import tir

from ..graph_descriptor import current_kernel_tag

MAX_PAIRS = 2

# ATEX and the merged graph source name the table differently: declare both weak.
KERNEL_NAME = "ai_core_kernel_{core}"

_SOURCE = (Path(__file__).parent / "moe_pool_rebase.c").read_text()
#: The renderer de-duplicates C functions by name, so each kernel's rebase gets suffixed names.
_registered: set[str] = set()


def core_id(core: int) -> str:
    """C identifier suffix of core ``core``'s rebase under the current kernel tag."""
    tag = current_kernel_tag()
    return str(core) if tag is None else f"{core}_{tag}"


def _pool_table_source(core: int) -> str:
    """`moe_pools_c<core>()`: this kernel's mempool table, whichever candidate name it has."""
    tag = current_kernel_tag()
    templates = (KERNEL_NAME,) if tag is None else (KERNEL_NAME, f"{tag}_{KERNEL_NAME}")
    names = [t.format(core=core) for t in templates]
    core = core_id(core)  # the identifiers below
    decls = "".join(f"extern mempool_t {n}_mempools[] __attribute__((weak));\n" for n in names)
    cands = ", ".join(f"{n}_mempools" for n in names)
    return (
        f"#ifndef MOE_POOL_TABLE_C{core}\n#define MOE_POOL_TABLE_C{core}\n"
        '#pragma clang diagnostic push\n#pragma clang diagnostic ignored "-Wignored-attributes"\n'
        f"{decls}"
        "#pragma clang diagnostic pop\n"
        # volatile: a defined weak symbol is a non-null constant, and -Werror rejects testing it
        f"static mempool_t* volatile const moe_pool_cands_c{core}[] = {{{cands}}};\n"
        f"static inline mempool_t* moe_pools_c{core}(void) {{\n"
        f"    for (unsigned i = 0; i < sizeof(moe_pool_cands_c{core}) / sizeof(void*); i++)\n"
        f"        if (moe_pool_cands_c{core}[i]) return moe_pool_cands_c{core}[i];\n"
        "    return (mempool_t*)0;\n}\n#endif\n"
    )


def _rebase_source(core: int) -> str:
    cid = core_id(core)
    return _pool_table_source(core) + _SOURCE.replace("@CORE@", cid).replace(
        "@KERNEL@_mempools", f"moe_pools_c{cid}()"
    )


def _rebase_arguments() -> list:
    """The rebase's C arguments: ids, pos, n_experts, npairs, then MAX_PAIRS pairs."""
    pairs = [
        FunctionArgument(name=f"{field}{q}", type=kind)
        for q in range(MAX_PAIRS)
        for field, kind in (
            ("slot", FunctionArgumentType.ADDRESS),
            ("table", FunctionArgumentType.ADDRESS),
            ("slab", FunctionArgumentType.UINT64),
        )
    ]
    return [
        FunctionArgument(name="ids", type=FunctionArgumentType.ADDRESS),
        FunctionArgument(name="pos", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="n_experts", type=FunctionArgumentType.UINT64),
        FunctionArgument(name="npairs", type=FunctionArgumentType.UINT64),
        *pairs,
    ]


def _rebase_values(slots, tables) -> dict:
    """The pair arguments (slot0/table0/slab0 ...), unused ones repeating pair 0."""
    kw = {}
    for q in range(MAX_PAIRS):
        slot, table = (slots[q], tables[q]) if q < len(slots) else (slots[0], tables[0])
        kw.update({f"slot{q}": slot, f"table{q}": table, f"slab{q}": _slab(table)})
    return kw


def _wide(slot: tir.Buffer, table: tir.Buffer) -> bool:
    """Whether ``slot`` is as wide as its table: a whole cache, re-pointed by one slot."""
    return tuple(int(s) for s in slot.shape) == tuple(int(s) for s in table.shape)


def _intrinsic(core: int) -> str:
    """Register (once) and name core ``core``'s rebase function."""
    name = f"moe_pool_rebase_c{core_id(core)}"
    if name not in _registered:
        intrinsic_registry.set(
            name=name, arguments=_rebase_arguments(), implementation=_rebase_source(core)
        )
        _registered.add(name)
    return name


def _nbytes(buf: tir.Buffer) -> int:
    lanes = str(buf.dtype).split("x")
    per = np.dtype(lanes[0]).itemsize * (int(lanes[1]) if len(lanes) > 1 else 1)
    return int(np.prod([int(s) for s in buf.shape])) * per


def _slab(table: tir.Buffer) -> int:
    """Bytes of one expert (one slot) of ``table``: the step a rebase moves its slot by."""
    return _nbytes(table) // int(table.shape[0])


class MoePoolRebase(ScriptOp):
    """Re-point up to MAX_PAIRS slot pools at expert ``ids.flat[pos]`` of their tables."""

    ids = Arg(tir.Buffer, description="int32x64 expert ids (e.g. a router's route buffer).")
    pos = Arg(int, kw=True, description="Element index of the expert id in ``ids``.")
    core = Arg(int, kw=True, description="AI core whose mempool table is rebased.")
    slot0 = Arg(
        tir.Buffer,
        kw=True,
        description="Slot input (own pool): one expert, or as wide as the table, whose first "
        "expert then becomes the chosen one; only that first expert is defined after a rebase.",
    )
    table0 = Arg(tir.Buffer, kw=True, description="(E, *expert) expert table input.")
    slot1 = Arg(tir.Buffer | None, default=None, kw=True, description="")
    table1 = Arg(tir.Buffer | None, default=None, kw=True, description="")
    generation = Arg(HardwareGeneration | None, default=None, kw=True, description="")

    def pairs(self) -> list[tuple[tir.Buffer, tir.Buffer]]:
        return [
            (getattr(self, f"slot{q}"), getattr(self, f"table{q}"))
            for q in range(MAX_PAIRS)
            if getattr(self, f"slot{q}") is not None
        ]

    def n_experts(self) -> int:
        return int(self.table0.shape[0])

    def validate(self) -> None:
        if str(self.ids.dtype) != "int32x64":
            raise ValueError(f"ids must be int32x64, got {self.ids.dtype}")
        if not 0 <= int(self.pos) < _nbytes(self.ids) // 4:
            raise ValueError(f"pos {self.pos} outside ids {tuple(self.ids.shape)}")
        for q in range(MAX_PAIRS):
            if (getattr(self, f"slot{q}") is None) != (getattr(self, f"table{q}") is None):
                raise ValueError(f"slot{q} and table{q} go together")
        for q, (slot, table) in enumerate(self.pairs()):
            expert = tuple(int(s) for s in table.shape[1:])
            if not _wide(slot, table) and expert != tuple(int(s) for s in slot.shape):
                raise ValueError(
                    f"pair {q}: table {tuple(table.shape)} is neither (E, *{tuple(slot.shape)}) "
                    "nor the slot's own shape"
                )
            if table.dtype != slot.dtype:
                raise ValueError(f"pair {q}: table {table.dtype} vs slot {slot.dtype}")
            if int(table.shape[0]) != self.n_experts():
                raise ValueError("every table must hold the same number of experts")
            if slot.scope() not in (str(A.DDR), str(A.DDR1)):
                raise ValueError(f"pair {q}: slot must be a DDR/DDR1 kernel input")

    def infer_outputs(self) -> dict:
        return {}

    def implementation(self) -> None:
        pairs = self.pairs()
        kw = _rebase_values(*zip(*pairs))
        core = int(self.core)
        with A.script():
            with A.Invoke(core=core):
                A.call_extern(
                    "void",
                    _intrinsic(core),
                    ids=self.ids,
                    pos=int(self.pos),
                    n_experts=self.n_experts(),
                    npairs=len(pairs),
                    **kw,
                )

    def emulate(self) -> None:  # type: ignore[override]
        e = int(np.asarray(self.ids).reshape(-1)[int(self.pos)])
        if not 0 <= e < self.n_experts():
            raise ValueError(f"expert id {e} out of range")
        for slot, table in self.pairs():
            view = np.asarray(slot)
            (view[0] if _wide(slot, table) else view)[...] = np.asarray(table)[e]


_moe_pool_rebase = register_op(
    MoePoolRebase, "llm.moe_pool_rebase", generation=HardwareGeneration.EUROPA, atomic=False
)


def pool_rebase(ids, slots, tables, *, pos: int, core: int):
    """Re-point ``slots[q]`` at ``tables[q][ids.flat[pos]]`` on ``core``; ~1.7 us per pair."""
    slots, tables = list(slots), list(tables)
    if not 0 < len(slots) == len(tables) <= MAX_PAIRS:
        raise ValueError(f"1..{MAX_PAIRS} slot/table pairs, got {len(slots)}/{len(tables)}")
    kw = {}
    for q, (slot, table) in enumerate(zip(slots, tables)):
        kw[f"slot{q}"], kw[f"table{q}"] = slot, table
    from .call_liveness import keep_live_after_call

    _moe_pool_rebase(ids, pos=pos, core=core, **kw)
    keep_live_after_call(ids)
    return slots
