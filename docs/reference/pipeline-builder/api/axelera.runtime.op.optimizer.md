---
title: "axelera.runtime.op.optimizer"
---
# `axelera.runtime.op.optimizer`


Fusion policies for `.optimized()`.

`Seq.optimized(policy=...)` takes one of `policies()` for one call. The two
context managers here set that choice for every `.optimized()` call made inside a
`with` block.

This module is `op.optimizer`.

## Summary

| Name | Description |
|------|-------------|
| [policies](#policies) | Return the valid policies: the modes plus every registered kernel name. |
| [optimize_policy](#optimize_policy) | Within this block, `.optimized()` selects fusion kernels by `policy`. |
| [optimization_disabled](#optimization_disabled) | Within this block, `.optimized()` fuses nothing and returns the pipeline as written. |

---

### policies

```python
policies() -> tuple[str, ...]
```

Return the valid policies: the modes plus every registered kernel name.

A policy is what `Seq.optimized(policy=...)` and `optimize_policy` take.
`'auto'` picks a kernel for each fusion from what the host offers, `'none'`
disables fusion, and a kernel name (`'cl'`, `'simd'`, `'vulkan'`) forces that
kernel wherever a rule offers it.

---

### optimize_policy

```python
optimize_policy(policy: str | None = 'inherit')
```

Within this block, `.optimized()` selects fusion kernels by `policy`.

When a forced kernel reached no rule in the block, a warning says so as the block
ends, unless a rule logged why it declined, so a run on the default path is not
mistaken for one on the forced kernel.

**Args:**

- **policy**: One of `policies()`, a mode (`'auto'`, `'none'`) or a registered kernel name, or `'inherit'` to leave the active policy as it is. Any other value raises ValueError, so a typo cannot pick a kernel. `None` means `'inherit'` and is deprecated, with a DeprecationWarning, because it reads like the `'none'` policy, which disables fusion.

**Examples:**

```python
default = pipeline.optimized()
with op.optimizer.optimize_policy('simd'):
    forced = pipeline.optimized()  # the same as pipeline.optimized(policy='simd')
```

---

### optimization_disabled

```python
optimization_disabled()
```

Within this block, `.optimized()` fuses nothing and returns the pipeline as written.

**Examples:**

```python
optimized = pipeline.optimized()
with op.optimizer.optimization_disabled():
    baseline = pipeline.optimized()  # the pipeline as written, to compare against
```
