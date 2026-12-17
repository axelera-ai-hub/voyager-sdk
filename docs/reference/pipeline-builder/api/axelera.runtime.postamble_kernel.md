---
title: "axelera.runtime.postamble_kernel"
---
# `axelera.runtime.postamble_kernel`


What a postamble kernel is, and the fused kernels the optimizer builds from one.

One of three `postamble*` modules: `postamble` is what a caller declares,
`postamble_selector` is what a model's own metadata selects, and `postamble_kernel`
is what being a kernel means.

A postamble kernel (`PostambleKernel`) runs a model's tail in place of the graph the
compiler left in the `.axm`, and computes exactly what that graph computes, whatever
runs after it. The operators a pipeline runs after the model (a decode, a suppression,
a mask assembly) read what it emits. Where one native pass can do the tail and their
work together, that pass is a class of its own, a fused kernel (`FusedTailKernel`),
and the tail kernel names it in `fused_kernels()`. One optimizer rule does the rest
for every kernel, built in or a customer's.

A fused kernel states everything about the fold, because it is the fold:

- `absorbable(source)` names the runs of operator classes it can take over after the
  tail kernel `source`;
- `can_absorb(source, run)` declines one with a reason, for operators it cannot honor;
- `honours(operator)` names the fields of that operator whose effect it reproduces;
  every other public field must be refused by `can_absorb` when it differs from what
  the kernel computes;
- `data_flow(run)` states which values each operator of a run reads, for a run whose
  values a pipeline routes through `par` branches rather than one after the other;
- `output_spec()` states what its rows mean.
- `placed_on` and `runs_on` state where it runs, which a fusion report shows; a
  kernel that states nothing is reported with None.

What it returns is fixed by its class: the class does one job, whatever run it absorbed.
The rule finds a run some fused class of the tail kernel offers, and builds that class
from the tail kernel and the operators of the run, so which class runs is decided by which
run the pipeline holds. It places the fused kernel where the program's operators it
replaced were, after the model's container, which keeps the operators `op.load` built
that no fold took (`axelera.runtime.op.fusion.tail_fold`).

The operators the fused kernel took over stay the owners of their policy: it reads their
fields each time it runs, so a threshold set on one after the fold, found with
`node(cls=...)` on either pipeline, changes what it computes. What was folded, and with
which parameters, reads off the fused kernel as `absorbed`: one `Absorbed` record per
operator, a value built from the operators as they are now, which `dump()` prints.

Neither mixin subclasses `Operator`: `Operator.__init_subclass__` applies
`dataclass()` to every subclass and registers every public one. Kernels are written
`class MyTail(PostambleKernel, Operator)` and `class MyDecode(FusedTailKernel,
Operator)`.

## Summary

| Name | Description |
|------|-------------|
| [Absorbed](#absorbed) | One operator a fused kernel has taken over, as that operator's own serialized spec. |
| [DataFlow](#dataflow) | Which values each operator of a run reads, and which ones the fused kernel returns. |
| [FusedTailKernel](#fusedtailkernel) | Mixin for a kernel the optimizer builds from a tail kernel and the run after it. |
| [ModelTail](#modeltail) | What a model's outputs pass through on the host first, where a fold can start. |
| [OutputSpec](#outputspec) | What one row a kernel emits means. |
| [PostambleKernel](#postamblekernel) | Mixin for a kernel that runs a model's tail, and only that. |
| [Value](#value) | One value inside an absorbed run: what operator `step` of the run returns. |
| [operator_fields](#operator_fields) | Return the public constructor fields of an operator class: its parameter group. |

---

### Absorbed

One operator a fused kernel has taken over, as that operator's own serialized spec.

`spec` is what `Operator.serialize()` returns for it: the type the operator
registry knows it by, and every parameter, default or not, and
`Operator.deserialize` rebuilds it. The group moves whole, and the record is a
value that does not change when the operator does. It is made in memory, so nothing
only a saved package needs is refused here, and a parameter no tag could name (a
class or namedtuple that does not resolve to itself) is kept as the live object.
The record is plain data that JSON and TOML write only when no parameter is one.

A fused kernel that took over several operators carries one record each, in data-flow
order: an operator comes after every operator whose value it reads. That order
describes a run whichever way the pipeline routes the values between its steps (one
after the other, or across the branches of a `par`), because routing carries no
parameters and computes nothing; which value goes where is the kernel's own
arithmetic.

**Constructor:**

```python
__init__(spec: dict)
```

**Properties:**

- **`name`** (`str`): The class name of the operator absorbed.
- **`params`** (`dict`): The parameters the operator was built with, its defaults included, as values.

**Methods:**

#### classmethod of

```python
of(operator) -> Absorbed
```

Return the record for absorbing `operator`.

#### classmethod from_record

```python
from_record(entry: dict) -> Absorbed
```

Rebuild from the plain form `as_record` returns.

#### as_record

```python
as_record() -> dict
```

Return the record's spec, plain data unless it keeps a live object (see above).

#### rebuild

```python
rebuild()
```

Return an operator equal to the one absorbed.

---

### DataFlow

Which values each operator of a run reads, and which ones the fused kernel returns.

The first operator of a run reads every value the model emits, in order, so it has no
entry. Each operator returns one value (a tuple counts as one).

**Args:**

- **reads**: One entry per operator after the first, in run order: the values it is called with, as positional arguments in this order.
- **returns**: The values the fused kernel returns, in order. One value is returned as itself; several reach the next step as separate arguments.

**Constructor:**

```python
__init__(reads: tuple[tuple[Value, ...], ...], returns: tuple[Value, ...])
```

**Methods:**

#### classmethod chain

```python
chain(length: int) -> DataFlow
```

Each operator reads what the one before it returns, and the last one's is returned.

---

### FusedTailKernel

Mixin for a kernel the optimizer builds from a tail kernel and the run after it.

Use with `Operator`. The constructor takes `(source, absorbed=(), name='')`:
`source` is the tail kernel it replaces, whose configuration it reads, and
`absorbed` the operators of one run `absorbable(source)` offers. It stores
`source`, and `self.validate_absorbed(source, absorbed)` as `absorbed_operators`,
and reads each policy field from those operators when it runs. A class that needs
more setup calls it first.

Each call checks that the fold still holds (`refusal`): a field changed on an
absorbed operator after the fold, to a value the kernel refuses, raises `ValueError`
rather than return what the program would not.

A fused kernel is the optimizer's: `op.load` refuses one in either `Postamble`
slot, and a pipeline holding one does not serialize, because a package holds the
program and the process that loads it folds again for its own host.

**Constructor:**

```python
__init__(source, absorbed=(), name: str = '')
```

**Properties:**

- **`placed_on`** (`Placement | None`): Where this kernel runs, for a fusion report; None for a kernel that does not say.
- **`runs_on`** (`Placement | None`): Where this kernel runs now; `placed_on` unless the class falls back at run time.
- **`decoded_outputs`**: The model outputs this kernel reads; those of `source` unless a class says more.
- **`absorbed`** (`tuple[Absorbed, ...]`): What this kernel absorbed, as records of the operators' parameters now.
- **`children`** (`list`): The operators this kernel absorbed, so `nodes()` and `node(cls=...)` find them.

**Methods:**

#### classmethod absorbable

```python
absorbable(source) -> tuple[tuple[type, ...], ...]
```

Return the runs of operator classes this class can take over after `source`.

Each run is in data-flow order. `source` is the tail kernel instance, because
what can follow a tail depends on the head it was built for.

#### classmethod can_absorb

```python
can_absorb(source, run) -> tuple[str, str] | None
```

None when this class computes what `source` and `run` do, else `(reason, hint)`.

`run` is the authored operators, one per class of an `absorbable()` run. Refuse
every value of a field `honours` does not name that the kernel would not compute
the same with: the fold carries that field, but nothing reads it.

#### classmethod honours

```python
honours(operator: type) -> frozenset[str]
```

Return the fields of `operator` whose effect this class reproduces.

#### classmethod data_flow

```python
data_flow(run: tuple[type, ...]) -> DataFlow
```

Return which values each operator of `run` reads, one of `absorbable()`.

The optimizer folds the run wherever the pipeline routes those values to those
operators, one after the other or across the branches of a `par`, and declines
where it routes anything else. The default is a chain: each operator reads what the
one before it returns.

#### output_spec

```python
output_spec() -> OutputSpec | None
```

Return what a row this kernel emits means, or None for a kernel that states nothing.

The frame-context record is the absorbed operators' own, so a kernel that states
its rows states them as an absorbed operator records them, or it does not fold.

#### validate_absorbed

```python
validate_absorbed(source, absorbed) -> tuple
```

Check `absorbed` against this class's own declaration, and return the operators.

Call from the constructor. `absorbed` holds operators, as the optimizer passes
them, or `Absorbed` records, which are rebuilt into the operators they describe.
A run built by hand is held to what the optimizer would have accepted, and each
operator must have a spec to record, which a class the operator registry does not
know has not. The kernel
becomes the parent of each operator it rebuilt from a record; the optimizer adopts
the authored operators once a fold commits, so a fold it declines leaves them as
they were.

---

### ModelTail

What a model's outputs pass through on the host first, where a fold can start.

A model has one of two tails. A `PostambleKernel` stands for the subgraph the
compiler cut from the original model, and runs in its place. A model with no subgraph
cut has its output program (`mega.OutputProgram`): the dequantize `op.load` ends
it with, after a depad where the output is padded. The tail names the fused kernels
the optimizer may build from it and the operators after it.

`decoded_outputs` names the model outputs the tail reads, by position; None (the
default) reads all of them.

**Methods:**

#### fused_kernels

```python
fused_kernels() -> tuple[type, ...]
```

Return the `FusedTailKernel` classes the optimizer may build from this tail.

An instance method, so a class can name its fused kernels below the class that
names them, and resolve them when the optimizer asks.

#### output_spec

```python
output_spec() -> OutputSpec | None
```

Return what a row this tail emits means, or None for a tail that states nothing.

#### stands_for

```python
stands_for() -> tuple
```

Return the pipeline's operators this tail is, which a fold built from it replaces.

A postamble kernel is one operator `op.load` placed; an output program is the
steps `op.load` ended the model with.

---

### OutputSpec

What one row a kernel emits means.

**Args:**

- **box_format**: How a row spells its box: `CoordFormat.XYXY` for corners, `CoordFormat.XYWH` for center and size. None for a kernel that emits no box, such as raw regression deltas or a class map.
- **space**: The coordinate space of the box, `CoordSpace.MODEL_PIXEL` for every built-in kernel. None with no box.

**Constructor:**

```python
__init__(box_format: CoordFormat | None = None, space: CoordSpace | None = None)
```

---

### PostambleKernel

Mixin for a kernel that runs a model's tail, and only that. Use with `Operator`.

It computes what the graph it replaces computes. A tail that a native pass can fold
with the operators after it names that pass in `fused_kernels()`; one that cannot
names nothing and needs nothing below.

**Properties:**

- **`placed_on`** (`Placement | None`): Where this kernel runs, for a fusion report; None for a kernel that does not say.
- **`runs_on`** (`Placement | None`): Where this kernel runs now; `placed_on` unless the class falls back at run time.

---

### Value

One value inside an absorbed run: what operator `step` of the run returns.

`step` counts the run's operators from 0. `index` is None for the whole value the
step returns, or picks item `index` of it, as `op.itemgetter(index)` does:
`Value(0, 1)` is the second item of the tuple the run's first operator returns.

**Constructor:**

```python
__init__(step: int, index: int | None = None)
```

---

### operator_fields

```python
operator_fields(operator: type) -> tuple[str, ...]
```

Return the public constructor fields of an operator class: its parameter group.

`name` and `save` are where the operator sits in a pipeline, not what it computes,
and a fold declines an operator that saves anything.
