# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Find memory hazards in a compiled ALTO program, without a device.

Compile a kernel with ``AltoConfig(emit_output_axscript=True)`` and run

    python -m model_axscript.llm.evaluation.l2_hazard <out_dir>/output_axscript.py

It replays, per AI core and in program order, every DMA (exact byte ranges, and the two
buffers each one names), every device function call (``function_task``: its buffer arguments,
up to the end of their allocations) and every core-to-core sync, which orders the cores through
vector clocks. On each pool the memory planner hands to more than one buffer (L2
``l2_workspace`` and DDR ``ddr_workspace`` by default) it reports:

* aliased: one function call receives two different buffers on overlapping bytes;
* clobber: a read of buffer X whose bytes were last written, before it, by another buffer Y,
  with no later write of X covering them;
* race: a write of another buffer to the bytes of a read that nothing orders against it.

Ordering follows the Metis task semantics. A DMA start only queues the transfer; it is done at
the next ``poll_dma`` on its channel, which drains every start queued there, and one channel
runs its transfers in queue order. Two channels of a core are not ordered until a poll, and a
sync orders only the transfers its core polled before it. A function call runs to completion
before the next task of its core.

Europa has no polls: a ``dma_command_task`` queues one transfer (one row per y step of a
two-dimensional transfer) and produces a software token when it finishes. Commands of one
channel may finish in any order, so a ``token_task`` consuming a token of that channel says only
that one of them did: every open command is done once as many tokens as commands have been
consumed. A call argument may reach from its offset to the end of its allocation or of the
buffer it views (``tensor_info`` states no strides), and surely writes only the shape and dtype
it states: only those bytes can hide another buffer's earlier write. A task the
replay does not model that names the checked pool, a task outside an AI core that does, any
other statement but an allocation that does, or a payload it cannot parse makes the program
uncheckable.

Every finding fails the check, races included: a race is a result that depends on timing (on
Metis, unpinned band outputs showed up as races and gave wrong rows). A program the replay
cannot follow (a sync that never completes, a DMA never polled, a DMA or a call argument whose
buffer, size or placement is unknown) raises :class:`UncheckableProgram` instead of a partial
verdict. Datapath engines read and write L1 without DMAs, so L1 is not checked.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from dataclasses import dataclass, field

_PWORD_BYTES = {
    "int8x64": 64,
    "uint8x64": 64,
    "float16x64": 128,
    "bfloat16x64": 128,
    "float32x64": 256,
    "int32x64": 256,
    "uint64x64": 512,
}

#: Pools the memory planner hands to more than one buffer over a program.
DEFAULT_POOLS = ("l2_workspace", "ddr_workspace")

#: The address arguments a runtime function only reads, and those it only writes. An argument
#: in neither set, or any argument of a function not listed here, is taken to be read, then
#: written.
_FUNCTION_ARGS = {
    "update_cache": (
        frozenset({"k_update", "v_update", "seq_pos"}),
        frozenset({"k_full", "v_full"}),
    ),
    "copy_conv_window": (frozenset({"input", "valid_len"}), frozenset({"state"})),
}

#: Bytes per element of a scalar dtype: those a device function's ``tensor_info`` takes
#: (``axelera.aipu.atex`` ``DataType``) and the compiler's buffer item sizes for them.
_DTYPE_BYTES = {
    "int8": 1,
    "uint8": 1,
    "float8": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
}

_PAGE = 1 << 16


class UncheckableProgram(ValueError):
    """The program cannot be replayed faithfully, so there is no verdict."""


@dataclass
class Access:
    clock: tuple
    core: int
    line: int
    rw: str
    lo: int
    hi: int
    buffer: str
    op: str
    #: The DMA channel (a Metis ``ch_idx``, a Europa target such as ``hp_dma_0``), None for a
    #: function call.
    channel: int | str | None = None
    #: This core's clock when the access is complete: the poll that drains a DMA.
    end: int | None = None
    #: Where a write surely ends, when it may reach further (``hi``): a call writes its
    #: argument's stated shape for certain, the rest of the allocation only maybe.
    sure_hi: int | None = None

    @property
    def sure(self) -> tuple[int, int]:
        return self.lo, self.hi if self.sure_hi is None else self.sure_hi

    @property
    def tick(self) -> int:
        return self.clock[self.core]


@dataclass
class Report:
    aliased: list = field(
        default_factory=list
    )  #: (function, core, line, buffer a, buffer b, lo, hi)
    clobbers: list = field(default_factory=list)  #: (read Access, write Access, lo, hi)
    races: list = field(default_factory=list)  #: (read Access, write Access, lo, hi)
    accesses: int = 0

    @property
    def ok(self) -> bool:
        """No aliased call, no clobbered read and no race."""
        return not self.aliased and not self.clobbers and not self.races


def _allocations(lines):
    """Buffer aliases, each PWORD buffer's size, and the (pool, offset) it is placed at."""
    alias, nbytes, placed = {}, {}, {}
    for ln in lines:
        m = re.match(
            r'\s+(\w+) = A\.(?:alloc_buffer|Buffer)\(.*"allocation_offset": (\d+), '
            r'"allocation_pool": "(\w+)"',
            ln,
        )
        if m:
            placed[m.group(1)] = (m.group(3), int(m.group(2)))
        m = re.match(r"\s+(\w+) = A\.(?:alloc_buffer|Buffer)\(.*data=(\w+)\.data", ln)
        if m:
            alias[m.group(1)] = m.group(2)
        m = re.match(r'\s+(\w+) = A\.(?:alloc_buffer|Buffer)\(\(([\d, ]*)\),? ?"(\w+)"', ln)
        width = m and (_PWORD_BYTES.get(m.group(3)) or _DTYPE_BYTES.get(m.group(3)))
        if width:
            n = 1
            for d in (int(x) for x in m.group(2).replace(" ", "").split(",") if x):
                n *= d
            nbytes[m.group(1)] = n * width
    return alias, nbytes, placed


def _payload(ln, task):
    m = re.search(r'call_packed\("' + task + r'", "(.*?)"(?:, |\))', ln)
    return m, json.loads(m.group(1).encode().decode("unicode_escape"))


def _named_buffers(ln, m):
    return re.findall(r", (\w+)\[[^\]]*\]", ln[m.end() - 2 :])


#: The value every field of a Europa DMA command payload must hold for the replay to model it
#: as flat byte ranges: no token beyond the one it produces on completion, no trigger, linked
#: list, fill, transform or over-allocation, an address step of 1 and a command that runs.
_COMMAND_FIELDS = {
    "tokens": {"extra": None, "produce": ["sw"], "consume": []},
    "triggers": {"extra": None, "start": None, "end": None},
    "xtype": 1,
    "src_xaddrinc": 1,
    "dst_xaddrinc": 1,
    "tran_size": 0,
    "fillval_mode": False,
    "transform_en": False,
    "enable": True,
    "clear": False,
    "disable": False,
    "stop": False,
    "pause": False,
    "resume": False,
    "overalloc_mode": 0,
    "ll_en": False,
    "ll_mode": False,
    "config": {"extra": None, "vector_mode": False},
}
#: Fields that do not move bytes; any value is accepted.
_COMMAND_FREE = frozenset(
    {
        "extra",
        "id",
        "src_address",
        "dst_address",
        "src_xbytesize",
        "dst_xbytesize",
        "fillval",
        "transform_type",
        "src_burstlen",
        "dst_burstlen",
        "src_osr_lmt",
        "dst_osr_lmt",
        "src_ms",
        "dst_ms",
        "ll_ms",
        "format",
        "ytype",
    }
)
#: Per format: its ``ytype`` and the row fields it must carry.
_COMMAND_FORMATS = {
    "one_dim": (0, ()),
    "two_dim": (1, ("src_yrowsize", "dst_yrowsize", "src_yaddrstride", "dst_yaddrstride")),
}
#: The ``call_packed`` tasks the replay models; any other that names a checked pool is not.
_MODELLED_TASKS = frozenset(
    {
        "start_dma_task",
        "poll_dma_task",
        "dma_command_task",
        "token_task",
        "function_task",
        "c2c_sync_task",
    }
)


def _rows(pl, line):
    """A Europa DMA command's transfers, one per row, in the Metis ``transfers`` form."""
    d = pl["payload"]
    fields = dict(_COMMAND_FIELDS)
    fmt = d.get("format")
    if fmt not in _COMMAND_FORMATS:
        raise UncheckableProgram(f"line {line}: DMA format {fmt} not modelled")
    fields["ytype"], row_fields = _COMMAND_FORMATS[fmt]
    bad = [k for k, v in fields.items() if d.get(k, KeyError) != v]
    bad += [k for k in d if k.startswith("tok_") and d[k] is not False]
    bad += [k for k in row_fields if k not in d]
    bad += [
        k
        for k in d
        if k not in fields
        and k not in _COMMAND_FREE
        and k not in row_fields
        and not k.startswith("tok_")
    ]
    # The master select is 1 for an L1 pool and 0 for L2 or DDR.
    bad += [
        f"{side}_ms"
        for side in ("src", "dst")
        if d.get(f"{side}_ms") != int(d[f"{side}_address"]["memory_pool_name"].startswith("l1_"))
    ]
    if d.get("src_xbytesize") != d.get("dst_xbytesize"):
        bad.append("xbytesize")
    if row_fields and d["src_yrowsize"] != d["dst_yrowsize"]:
        bad.append("yrowsize")
    if bad:
        raise UncheckableProgram(f"line {line}: DMA {', '.join(bad)} not modelled")
    return [
        {
            **{
                side: {
                    "memory_pool_name": d[f"{side}_address"]["memory_pool_name"],
                    "offset": d[f"{side}_address"]["offset"] + r * d.get(f"{side}_yaddrstride", 0),
                }
                for side in ("src", "dst")
            },
            "size": d["src_xbytesize"],
        }
        for r in range(d.get("src_yrowsize", 1))
    ]


def _op_label(pl):
    return next((x for x in pl.get("labels") or [] if x.startswith(("core_op", "atomic_op"))), "")


def _events(lines, pool):
    """Per core, in program order: (kind, payload, line)."""
    events, cur, indent = collections.defaultdict(list), None, 0
    for i, ln in enumerate(lines):
        line = i + 1
        if cur is not None and ln.strip() and len(ln) - len(ln.lstrip()) <= indent:
            cur = None
        m = re.match(r"(\s+)with A\.AICore\(core=(\d+)\):", ln)
        if m:
            cur, indent = int(m.group(2)), len(m.group(1))
        task = re.search(r'call_packed\("(\w+)"', ln)
        if pool in ln:
            if task is None and not re.match(r"\s+\w+ = A\.(?:alloc_buffer|Buffer)\(", ln):
                raise UncheckableProgram(
                    f"line {line}: a statement the replay does not model names {pool}"
                )
            if task and (cur is None or task.group(1) not in _MODELLED_TASKS):
                where = "outside any AI core" if cur is None else "not modelled"
                raise UncheckableProgram(f"line {line}: a {task.group(1)} {where} names {pool}")
        if task is None or cur is None:
            continue
        try:
            _event(events[cur], ln, line)
        except UncheckableProgram:
            raise
        except (KeyError, ValueError, TypeError, IndexError, AttributeError) as e:
            raise UncheckableProgram(f"line {line}: cannot parse {task.group(1)}: {e!r}") from e
    return events


def _event(events, ln, line):
    """Append the event of one ``call_packed`` line of a core, if the replay has one."""
    if 'call_packed("start_dma_task"' in ln:
        m, pl = _payload(ln, "start_dma_task")
        bufs = _named_buffers(ln, m)
        if len(bufs) != 2:
            raise UncheckableProgram(
                f"line {line}: a DMA names {len(bufs)} buffers, not a source and a "
                f"destination: {bufs}"
            )
        events.append(("dma", (int(pl["ch_idx"]), pl["transfers"], _op_label(pl), bufs), line))
    elif 'call_packed("dma_command_task"' in ln:
        m, pl = _payload(ln, "dma_command_task")
        bufs = _named_buffers(ln, m)
        if len(bufs) != 2:
            raise UncheckableProgram(
                f"line {line}: a DMA names {len(bufs)} buffers, not a source and a "
                f"destination: {bufs}"
            )
        events.append(("command", (pl["target"], _rows(pl, line), _op_label(pl), bufs), line))
    elif 'call_packed("token_task"' in ln:
        _, pl = _payload(ln, "token_task")
        dma = [t for t in pl["targets"] if "dma" in t]
        if dma and (pl["mode"] != "consume" or len(pl["targets"]) != 1):
            raise UncheckableProgram(
                f"line {line}: a token {pl['mode']} on {pl['targets']} is not modelled"
            )
        if dma:
            events.append(("token", dma[0], line))
    elif 'call_packed("poll_dma_task"' in ln:
        _, pl = _payload(ln, "poll_dma_task")
        events.append(("poll", int(pl["ch_idx"]), line))
    elif 'call_packed("function_task"' in ln:
        m, pl = _payload(ln, "function_task")
        argv = [(k, v) for k, v in pl["argument_values"].items() if isinstance(v, dict)]
        bufs = _named_buffers(ln, m)
        if len(bufs) != len(argv):
            raise UncheckableProgram(
                f"line {line}: {pl.get('function_name')} takes {len(argv)} address "
                f"arguments but names {len(bufs)} buffers"
            )
        events.append(("func", (argv, bufs, pl.get("function_name", "")), line))
    elif 'call_packed("c2c_sync_task"' in ln and '\\"mode' in ln:
        _, pl = _payload(ln, "c2c_sync_task")
        targets = [int(t.split("_")[1]) for t in pl["targets"]]
        events.append((pl["mode"], targets, line))


def analyze(program: str, pool: str = "l2_workspace") -> Report:
    """Hazards on ``pool`` in an emitted ``output_axscript.py`` text."""
    lines = program.splitlines()
    alias, nbytes, placed = _allocations(lines)

    def root(name):
        seen = set()
        while name in alias and name not in seen:
            seen.add(name)
            name = alias[name]
        return re.sub(r"_global_l1(_\d+)?$", "", name)

    events = _events(lines, pool)
    report = Report()
    cores = sorted(events)
    if not cores:
        return report
    vc = {c: [0] * (max(cores) + 1) for c in cores}
    chan = collections.defaultdict(collections.deque)
    queued = collections.defaultdict(list)  # (core, channel) -> DMA accesses not yet polled
    commands = collections.Counter()  # (core, Europa channel) -> commands not yet consumed
    pos = {c: 0 for c in cores}
    acc: list[Access] = []

    def record(c, line, rw, lo, hi, buf, op, channel=None):
        a = Access(tuple(vc[c]), c, line, rw, lo, hi, buf, op, channel)
        if channel is None:
            a.end = a.tick
        else:
            queued[(c, channel)].append(a)
        acc.append(a)

    def call(c, line, argv, bufs, fname):
        reads_only, writes_only = _FUNCTION_ARGS.get(fname, (frozenset(), frozenset()))
        spans, written = [], []
        for (arg, loc), b in zip(argv, bufs):
            info, loc = loc.get("tensor_info"), loc.get("address", loc)
            if loc["memory_pool_name"] != pool:
                continue
            o = loc["offset"]
            end, sure_end = _arg_ends(b, o, pool, info, nbytes, placed, alias, line)
            span = (o, end, root(b))
            spans.append(span)
            if arg not in writes_only:
                record(c, line, "R", *span, "function:" + fname)
            if arg not in reads_only:
                written.append((span, sure_end))
        # The call reads its arguments before it writes them: a write sharing the reads' tick
        # would order before them and hide a clobber of the buffer it reads.
        vc[c][c] += 1
        for span, sure_end in written:
            record(c, line, "W", *span, "function:" + fname)
            acc[-1].sure_hi = sure_end
        for i, a in enumerate(spans):
            for b in spans[i + 1 :]:
                if a[2] != b[2] and a[0] < b[1] and b[0] < a[1]:
                    report.aliased.append(
                        (fname, c, line, a[2], b[2], max(a[0], b[0]), min(a[1], b[1]))
                    )

    def access(c, kind, pl, line):
        if kind == "func":
            call(c, line, *pl)
            return
        channel, transfers, op, bufs = pl
        src, dst = root(bufs[0]), root(bufs[1])
        for t in transfers:
            for side, rw, b in (("src", "R", src), ("dst", "W", dst)):
                if t[side]["memory_pool_name"] == pool:
                    o = t[side]["offset"]
                    record(c, line, rw, o, o + t["size"], b, op, channel)
        if kind == "command":
            commands[(c, channel)] += 1

    progress = True
    while progress:
        progress = False
        for c in cores:
            while pos[c] < len(events[c]):
                kind, pl, line = events[c][pos[c]]
                if kind == "consume":
                    if not all(chan[(t, c)] for t in pl):
                        break
                    for t in pl:
                        vc[c] = [max(a, b) for a, b in zip(vc[c], chan[(t, c)].popleft())]
                else:
                    vc[c][c] += 1
                if kind == "produce":
                    for t in pl:
                        chan[(c, t)].append(list(vc[c]))
                elif kind == "poll":
                    for a in queued.pop((c, pl), []):
                        a.end = vc[c][c]
                elif kind == "token":
                    if not commands[(c, pl)]:
                        raise UncheckableProgram(
                            f"line {line}: a token consume with no DMA command open"
                        )
                    # A token says one command finished, not which: every open command is
                    # known done only once none is left open.
                    commands[(c, pl)] -= 1
                    if not commands[(c, pl)]:
                        for a in queued.pop((c, pl), []):
                            a.end = vc[c][c]
                elif kind in ("func", "dma", "command"):
                    try:
                        access(c, kind, pl, line)
                    except UncheckableProgram:
                        raise
                    except (KeyError, ValueError, TypeError, IndexError, AttributeError) as e:
                        raise UncheckableProgram(f"line {line}: cannot read {kind}: {e!r}") from e
                pos[c] += 1
                progress = True
    stuck = [(c, events[c][pos[c]]) for c in cores if pos[c] < len(events[c])]
    if stuck:
        raise UncheckableProgram(
            "the syncs never complete: "
            + "; ".join(f"core {c} waits on {pl} at line {line}" for c, (_, pl, line) in stuck)
        )
    unconsumed = [(k, n) for k, n in commands.items() if n]
    if unconsumed:
        (c, ch), n = unconsumed[0]
        raise UncheckableProgram(f"core {c}: {n} DMA command(s) on {ch} never consumed")
    queued = {k: v for k, v in queued.items() if v}
    if queued:
        (c, ch), pending = next(iter(queued.items()))
        raise UncheckableProgram(
            f"core {c}: a DMA on channel {ch} at line {pending[0].line} is never polled"
        )
    report.accesses = len(acc)
    _find_hazards(acc, report)
    return report


def _arg_ends(buf, offset, pool, info, nbytes, placed, alias, line):
    """Where a call argument at ``offset`` may end and where it surely ends. A ``tensor_info``
    carries no strides, so a view may reach anywhere up to the end of the root allocation it
    views; it surely covers only its own stated shape and dtype (or its own allocation, and
    nothing for a view with no size of its own)."""
    chain, seen = [buf], {buf}
    while chain[-1] in alias and alias[chain[-1]] not in seen:
        chain.append(alias[chain[-1]])
        seen.add(chain[-1])
    sized = [n for n in chain if n in nbytes]
    if not sized:
        raise UncheckableProgram(f"line {line}: no size for call argument {buf}")
    root = sized[-1]
    where, start = placed.get(root) or placed.get(buf) or (None, None)
    if where is None:
        if info is not None:
            raise UncheckableProgram(f"line {line}: call argument {buf} is not placed")
        where, start = pool, offset
    if where != pool:
        raise UncheckableProgram(f"line {line}: call argument {buf} is placed in {where}")
    end = start + nbytes[root]
    if not start <= offset < end:
        raise UncheckableProgram(
            f"line {line}: call argument {buf} at {offset} lies outside its allocation"
        )
    if info is None:
        # A view with no size of its own surely writes nothing: its extent is not known.
        own = nbytes[buf] if sized[0] == buf else 0
        return end, min(end, offset + own)
    if info["dtype"] not in _DTYPE_BYTES:
        raise UncheckableProgram(f"line {line}: call argument {buf} of dtype {info['dtype']}")
    size = _DTYPE_BYTES[info["dtype"]]
    for d in info["shape"]:
        size *= d
    return end, min(end, offset + size)


def _hb(a: Access, b: Access) -> bool:
    """``a`` is complete before ``b`` starts. A Metis channel (an int) runs its transfers in
    queue order; a Europa channel's commands are ordered only by the tokens they produce."""
    if a is b:
        return False
    if a.core == b.core and isinstance(a.channel, int) and a.channel == b.channel:
        return a.tick < b.tick
    return b.clock[a.core] >= a.end


def _covered(lo, hi, ivs) -> bool:
    pt = lo
    for a, b in sorted(ivs):
        if a > pt:
            return False
        pt = max(pt, b)
        if pt >= hi:
            return True
    return pt >= hi


def _clip(lo, hi, x: Access) -> tuple[int, int]:
    """The part of [lo, hi) that ``x`` surely writes, empty as (hi, hi)."""
    a, b = x.sure
    a, b = max(lo, a), min(hi, b)
    return (a, b) if a < b else (hi, hi)


def _find_hazards(acc: list[Access], report: Report) -> None:
    writes_at = collections.defaultdict(list)
    for w in acc:
        if w.rw == "W":
            for p in range(w.lo // _PAGE, (w.hi - 1) // _PAGE + 1):
                writes_at[p].append(w)
    for r in (a for a in acc if a.rw == "R"):
        ws = {
            id(w): w
            for p in range(r.lo // _PAGE, (r.hi - 1) // _PAGE + 1)
            for w in writes_at[p]
            if w.lo < r.hi and r.lo < w.hi
        }.values()
        own = [x for x in ws if x.buffer == r.buffer]
        for w in ws:
            if w.buffer == r.buffer:
                continue
            lo, hi = max(r.lo, w.lo), min(r.hi, w.hi)
            if _hb(w, r):
                # Only the bytes an own write surely writes can hide w.
                fixes = [_clip(lo, hi, x) for x in own if _hb(w, x) and _hb(x, r)]
                if _covered(lo, hi, fixes):
                    continue
                # An own write that nothing orders against w: which lands last is timing.
                racing = [_clip(lo, hi, x) for x in own if _hb(x, r) and not _hb(x, w)]
                if _covered(lo, hi, fixes + racing):
                    report.races.append((r, w, lo, hi))
                else:
                    report.clobbers.append((r, w, lo, hi))
            elif not _hb(r, w):
                report.races.append((r, w, lo, hi))


def _describe(kind, r, w, lo, hi):
    return (
        f"{kind}: {r.buffer} read (core {r.core} line {r.line} {r.op}) on "
        f"[{lo / 2**20:.3f}, {hi / 2**20:.3f}) MiB, last written by {w.buffer} "
        f"(core {w.core} line {w.line} {w.op})"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("program", help="output_axscript.py of a compiled kernel")
    ap.add_argument(
        "--pool",
        action="append",
        help=f"memory pool to check, repeatable (default: {' and '.join(DEFAULT_POOLS)})",
    )
    ap.add_argument("--max", type=int, default=20, help="findings printed per kind")
    args = ap.parse_args(argv)
    with open(args.program) as f:
        program = f.read()
    failed = False
    for pool in args.pool or DEFAULT_POOLS:
        try:
            rep = analyze(program, pool)
        except UncheckableProgram as e:
            print(f"{pool}: cannot check: {e}")
            failed = True
            continue
        for fname, c, line, a, b, lo, hi in rep.aliased[: args.max]:
            print(
                f"aliased: {fname} (core {c} line {line}) gets {a} and {b} on "
                f"[{lo / 2**20:.3f}, {hi / 2**20:.3f}) MiB"
            )
        for kind, items in (("clobber", rep.clobbers), ("race", rep.races)):
            seen = set()
            for r, w, lo, hi in items:
                key = (r.buffer, w.buffer, r.op, w.op)
                if key not in seen and len(seen) < args.max:
                    seen.add(key)
                    print(_describe(kind, r, w, lo, hi))
        print(
            f"{rep.accesses} accesses on {pool}: {len(rep.aliased)} aliased, "
            f"{len(rep.clobbers)} clobber, {len(rep.races)} race"
        )
        failed |= not rep.ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
