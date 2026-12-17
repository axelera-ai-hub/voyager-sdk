# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Evaluation suite for registered model implementations (accuracy + performance).

Import from the module that defines a name (`metrics`, `scoring`, `suite`, ...). The package
itself imports nothing: the metrics import torch, and a submodule that needs none of them
should not pull it in by importing its package.
"""
