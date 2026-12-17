---
title: "axelera.runtime.preamble_kernel"
---
# `axelera.runtime.preamble_kernel`


What a preamble kernel is.

The input-side mirror of `postamble_kernel`: `preamble` is what a caller declares,
and `preamble_kernel` is what being a kernel means.

A preamble kernel (`PreambleKernel`) runs in place of the graph the compiler left in
front of the network, and computes exactly what that graph computes. Declared as
`fused_kernel=` it also writes the model's input program (quantize, pad, layout), and
states that program as `writes_program`.

The operators a caller writes directly before `op.load` (a to-tensor, a cast, a
normalize) compute what the kernel reads. Where one pass can do their work and the
kernel's together, that pass is a class of its own, a fused head kernel
(`FusedHeadKernel`), and the preamble kernel names it in `fused_kernels()`. One
optimizer rule (`axelera.runtime.op.fusion.head_fold`) does the rest, for a built-in
kernel and a customer's alike, under the rules a fused tail kernel keeps
(`postamble_kernel`): every public field of an absorbed operator is honored or refused,
the absorbed operators stay the owners of their policy, and a fused kernel is never
declared.

Neither mixin subclasses `Operator`, for the reason `postamble_kernel` gives: kernels
are written `class MyKernel(PreambleKernel, Operator)` and
`class MyFused(FusedHeadKernel, Operator)`.

## Summary

| Name | Description |
|------|-------------|
| [FusedHeadKernel](#fusedheadkernel) | Mixin for a kernel the optimizer builds from a preamble kernel and the run in front of it. |
| [PreambleKernel](#preamblekernel) | Mixin for a kernel that runs a model's preamble, and only that. |
| [ProgramStep](#programstep) | One step of a tensor's input program, as the plan states it. |

---

### FusedHeadKernel

Mixin for a kernel the optimizer builds from a preamble kernel and the run in front of it.

Use with `Operator`. The constructor takes `(source, absorbed=(), name='')`:
`source` is the preamble kernel `op.load` built, whose configuration it reads, and
`absorbed` the caller's operators of one run `absorbable(source)` offers. It stores
`source`, and `self.validate_absorbed(source, absorbed)` as `absorbed_operators`,
and reads each policy field from those operators when it runs. It returns what
`source` returns, from what the run's first operator is handed.

Each call checks that the fold still holds (`refusal`), as a fused tail kernel's
does: a field changed on an absorbed operator after the fold, to a value the kernel
refuses, raises `ValueError` rather than return what the pipeline would not.

A fused kernel is the optimizer's: `op.load` refuses one in either slot of a
`Preamble` or a `Postamble`, and a pipeline holding one does not serialize. A run
never holds a step that writes a frame-context record (a letterbox, a resize, a crop):
the optimizer refuses it, since a kernel would drop the record.

**Methods:**

#### classmethod absorbable

```python
absorbable(source) -> tuple[tuple[type, ...], ...]
```

Return the runs of operator classes this class can take over in front of `source`.

Each run is in data-flow order and ends directly before `op.load`: its last
operator returns what `source` is handed.

#### classmethod can_absorb

```python
can_absorb(source, run) -> tuple[str, str] | None
```

None when this class computes what `run` and `source` do, else `(reason, hint)`.

#### classmethod honours

```python
honours(operator: type) -> frozenset[str]
```

Return the fields of `operator` whose effect this class reproduces.

#### validate_absorbed

```python
validate_absorbed(source, absorbed) -> tuple
```

Check `absorbed` against this class's own declaration, and return the operators.

---

### PreambleKernel

Mixin for a kernel that runs a model's preamble, and only that. Use with `Operator`.

`preamble_slot` names the `Preamble` slot the kernel is written for: `'kernel'`
for one that returns the graph's float tensors, `'fused_kernel'` (the default) for
one that returns the device input.

A fused kernel states the input program it writes as `writes_program`: one op kind
per step in the plan's order, e.g., `('permute', 'quantize', 'pad')`, for every input
tensor (a tensor that states no pad may leave it out), or one such tuple per input
tensor, in the boundary's order, for a model whose inputs have different programs.
`()` is the empty program, for a model whose input program has no step.
`op.load` refuses a fused kernel that states none or another program than the
model's. Each of its `boundary_infos` also carries `program`, that tensor's steps as
`ProgramStep` values, so the kernel reads the axes, scale, pairs and shapes it writes.

**Methods:**

#### fused_kernels

```python
fused_kernels() -> tuple[type, ...]
```

Return the `FusedHeadKernel` classes the optimizer may build from this kernel.

An instance method, so a class can name fused kernels defined below it.

---

### ProgramStep

One step of a tensor's input program, as the plan states it.

`kind` is the plan's op kind (`'permute'`, `'quantize'`, `'pad'`, `'reshape'`,
`'im2col'`) and `params` its payload: `axes`; `scale` and `zero_point`;
`pairs` and `value`; `shape`; `patch_size`. A fused preamble kernel reads each
value here rather than assume it.

**Constructor:**

```python
__init__(kind: str, params: dict)
```
