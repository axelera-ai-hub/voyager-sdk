---
title: "axelera.runtime.preamble"
---
# `axelera.runtime.preamble`


The `Preamble` object handed to `op.load` (see the `Preamble` class).

## Summary

| Name | Description |
|------|-------------|
| [Preamble](#preamble) | Names a kernel for `op.load` to run a model's *preamble*, or sets how its graph runs. |

---

### Preamble

Names a kernel for `op.load` to run a model's *preamble*, or sets how its graph runs.

When a model is compiled, the compiler may leave host work in front of the network in
two forms. Work its closed set of boundary steps can state (permute, quantize, pad,
reshape, im2col) becomes the model's *input program*, which `op.load` runs and the
optimizer can fold with your own preprocessing. Anything else (weights, arithmetic,
a concat) stays a small graph in the `.axm`: the *preamble* (the mirror of the
*postamble* after the network). `op.load` runs the preamble on onnxruntime or torch,
then the input program, unless you hand it a `Preamble`:

- `Preamble()`: run the graph on onnxruntime's defaults. It states that the graph
  runs, so no automatic choice of a kernel ever replaces it.
- `Preamble(session_options={...})`: as `Preamble()`, with onnxruntime's own
  `SessionOptions` attribute names set on the graph's session, e.g.,
  `Preamble(session_options={'intra_op_num_threads': 4})`. Refused for a `.pt2`
  preamble (torch's thread count is process-wide; the application sets it with
  `torch.set_num_threads`) and for a model with no preamble graph.
- `Preamble(kernel=MyKernel, **kwargs)`: run your kernel in the graph's place. The
  input program still runs after it. Refused for a model with no preamble graph: run
  that step before `op.load`, where the optimizer can still see it.
- `Preamble(fused_kernel=MyKernel, **kwargs)`: run your kernel in place of the graph
  *and* the input program. It returns the device input itself: quantized, padded and
  in device layout. It states the program it writes as `writes_program`, which
  `op.load` compares with the model's.

A kernel is built as `MyKernel(boundary_infos, model_width, model_height, **kwargs)`
(the size is read off the graph's first input by one rule, whether the graph runs or a
kernel stands in: a 4-D input gives its height and width, any other input the input
boundary's own size, and a 4-D input of unknown height or width is refused) and called
with exactly what the caller handed `op.load`, one array per model input in the
source model's order. It returns one array per input-boundary tensor, in the boundary's
order (a tuple for several). Each call checks the count of inputs, the count of values
returned, each value's exact shape and its dtype: the one stated, or, where the program
quantizes, any float, cast to float32 before the program.

An empty `Preamble()` and an omitted argument are different requests, which is why
this class defines no `__bool__`: an empty `Preamble` is a statement of intent, not
the absence of one.

Name the kernel as a class, or as a `"module:ClassName"` string, which `op.load`
imports. No built-in preamble kernel ships in this release, so a bare name is refused.
A class is stored as its import path, so a `Preamble` always holds a name a generated
recipe can import. Any `**kwargs` are the kernel's own parameters.

**Raises:**

- **ValueError**: if both `kernel` and `fused_kernel` are given; if `session_options` is given with either; if it names a setting the installed onnxruntime does not have; if kernel parameters are given with neither slot to receive them; or if a kernel class cannot be named importably (defined in `__main__`, or inside a function).

**Constructor:**

```python
__init__(kernel: Any = None, fused_kernel: Any = None, session_options: dict[str, Any] | None = None, **kwargs: Any)
```

**Methods:**

#### as_spec

```python
as_spec() -> dict[str, Any]
```

Return this Preamble as plain data, for a manifest or a recipe.

An empty Preamble is an empty mapping, not an absent one: the two are
different requests, and only the caller's own choice belongs in a package.

#### classmethod from_spec

```python
from_spec(spec: dict[str, Any]) -> Preamble
```

Rebuild a Preamble from `as_spec` output.
