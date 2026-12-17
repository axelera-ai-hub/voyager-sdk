# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-27B: the Qwen3.5 decoder at 27B, quantizable to the AxQ mixed format.

The kernel is the AxQ stack in `.axq_impl`; the reference model is Qwen3.5's -- see
qwen3_8.py for why there is no second implementation.

Registration is NOT an import side effect of this package; see the note in
`models.qwen3`. `implementation._BUNDLED_KERNELS` imports the kernel and
`architecture._BUNDLED_ARCHITECTURES` the reference, so a run path with no torch
installed can still resolve an implementation by name.
"""
