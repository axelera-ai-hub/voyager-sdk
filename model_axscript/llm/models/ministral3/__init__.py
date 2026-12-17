# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Ministral 3: the PyTorch reference architecture plus its Metis implementations.

Everything is imported from the module that owns it: `.ministral3` for the reference,
`.pipeline` for the host path, `.text_impl` for the decoder kernels, `.vision_impl` for the
Pixtral tower. The vision tower is a graph of its own, driven by
pipeline.Ministral3Pipeline, not an LLM layer implementation.

Registration is NOT an import side effect of this package; see the note in
`models.qwen3`.
"""
