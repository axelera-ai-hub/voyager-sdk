# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The per-step host inputs a decoder graph is fed, and the batch layout they are built from."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Sequence

import numpy as np
import numpy.typing as npt

# Additive mask sentinel: -30000 (not float32-min) so masked positions underflow
# exp to 0 while staying float18-representable (float32-min NaNs the device exp).
_MASK_NEG = np.float32(-30000.0)


def make_seq_pos(position: int | Sequence[int], rows: int | None = None) -> np.ndarray:
    """The seq_pos buffer (KV-cache write index), lane-packed: (ceil(rows / 64), 64) uint64.

    If position is scalar, every one of the `rows` lanes (default 1) holds that one index.
    A sequence of positions represents one position in the KV cache per batch index.
    The positions are packed into a vector that is 64-aligned.

    `rows` is the graph's batch: the kernel reads lane b for each row b < batch, so a batch
    over 64 needs ceil(rows / 64) PWORDs even when every row shares one position.
    """
    raw = np.atleast_1d(np.asarray(position)).reshape(-1)
    # astype(uint64) would wrap a -1 to 2**64-1 and the kernel would write the KV cache there.
    if raw.size == 0 or not np.issubdtype(raw.dtype, np.integer) or (raw < 0).any():
        raise ValueError(f"seq_pos positions must be non-negative integers, got {position!r}")
    positions = raw.astype(np.uint64)
    if rows is None:
        rows = positions.size
    if positions.size > rows:
        raise ValueError(f"{positions.size} seq_pos positions for {rows} batch rows")
    if positions.size == 1:
        return np.full((-(-rows // 64), 64), positions[0], dtype=np.uint64)
    out = np.zeros((-(-rows // 64), 64), dtype=np.uint64)
    out.flat[: positions.size] = positions
    return out


def make_state_slot(slot: int) -> np.ndarray:
    """A row index a verify call reads (its state slot, its undo row), as one int32 PWORD."""
    return np.full((1, 64), slot, dtype=np.int32)


def make_state_scale(base_write_slot: int) -> np.ndarray:
    """Multiplicative gate on a mixer's carried accumulator window (causal_conv1d's
    state_scale): 0.0 (reset) at a sequence start (base_write_slot 0), else 1.0 (continue).

    One (1, 1, 1) PWORD broadcast scalar (all lanes equal); the op broadcasts it over the
    K-1 window. Deriving it from position means each new prompt/window (which prefills from
    position 0) resets the accumulator automatically, and a future incremental chat that
    ingests new tokens at a running position > 0 continues it -- with no extra plumbing.
    """
    return np.full((1, 1, 1, 64), 0.0 if base_write_slot == 0 else 1.0, dtype=np.float32)


def make_valid_len(n_real: int) -> np.ndarray:
    """How many of a call's query rows are REAL, as one uint64 PWORD (1, 64).

    A right-padded prefill chunk hands causal_conv1d a T-row buffer of which only the
    first n_real are tokens. Without this the op persists the window from the tail of
    that buffer -- pad -- and the next decode step, plus every KV entry it writes,
    is computed from it. See ops/causal_conv1d.valid_len.
    """
    return np.full((1, 64), n_real, dtype=np.uint64)


def make_pad_mask(live) -> np.ndarray:
    """Which of a call's query slots hold a real token, per row: (batch, n_slots, 1, 64) float32.

    1.0 for a real token, 0.0 for a pad slot, the same value in every PWORD lane, so a kernel
    multiplies it over a row's activations to zero the pad (LFM2's short conv; see
    Implementation._pad_inputs). ``live`` is the (batch, n_slots) bool BatchLayout.slot_live
    returns.
    """
    live = np.asarray(live, dtype=bool)
    return np.repeat(live.astype(np.float32)[:, :, None, None], 64, axis=3)


def make_token_mask(valid_len: int, width: int) -> np.ndarray:
    """Per-token validity mask for one call, lane-packed (1, ceil(width/64), 64).

    1.0 for the first valid_len token slots, 0.0 for the rest. A mixer whose state is a
    sequential accumulator multiplies its gates by this, so padding a short final prefill
    chunk up to the compiled width is an exact no-op on that state rather than corrupting
    it -- see DecoderLayerImplementation._token_mask_inputs.
    """
    PWORD = 64
    blocks = max(1, -(-width // PWORD))
    mask = np.zeros(blocks * PWORD, dtype=np.float32)
    mask[: min(valid_len, blocks * PWORD)] = 1.0
    return mask.reshape(1, blocks, PWORD)


def make_token_ids(tokens: npt.ArrayLike) -> np.ndarray:
    """Token ids [batch, T] as int32 PWORDs (batch, ceil(T/64), 64), padded with -1 (a zero
    embedding row)."""
    tokens = np.atleast_2d(np.asarray(tokens))
    blocks = max(1, -(-tokens.shape[1] // 64))
    out = np.full((tokens.shape[0], blocks * 64), -1, np.int32)
    out[:, : tokens.shape[1]] = tokens
    return out.reshape(tokens.shape[0], blocks, 64)


def make_mask_query_positions(positions: npt.ArrayLike) -> np.ndarray:
    """Split-form absolute query positions, x64-packed: (1, n_positions, 2, 64).

    Column 0 = -64*(pos//64), column 1 = pos%64, each broadcast across the 64 lanes. This is
    what llm.sdpa_flash_europa's ``mask_query_positions`` takes: it REGENERATES the causal mask
    on-chip from these, instead of reading a dense (heads, seq, ctx/64) mask -- 2 MB rather than
    128 MB of DDR per layer call at chunk 1024 / ctx 4096, and no strided per-row mask DMA.

    Split rather than the raw position because the device adds a per-KV-tile term and evaluates
    the comparison in float18 (10-bit mantissa, exact only to 2048): both terms are multiples of
    64 bounded by the context, and the leftover lane offset stays in (-64, 64), so the sum is
    exact where it matters. Passing raw positions would break that.
    """
    pos = np.atleast_1d(np.asarray(positions, dtype=np.int64))
    out = np.zeros((1, pos.size, 2, 64), dtype=np.float32)
    out[0, :, 0, :] = (-64 * (pos // 64)).astype(np.float32)[:, None]
    out[0, :, 1, :] = (pos % 64).astype(np.float32)[:, None]
    return out


def rope_inv_freq(head_dim: int, rope_theta: float, zero_tail_factor: float = 1.0) -> np.ndarray:
    """The head_dim/2 half-rotation inverse frequencies, float64.

    A ``zero_tail_factor`` below 1 is the zero-tail form (LFM3): the first
    ``int(zero_tail_factor * head_dim) // 2`` follow the FULL head's progression
    ``theta ** (-2j / head_dim)`` and the rest are 0, so their dimensions pass unrotated.
    This is not HuggingFace's ``partial_rotary_factor`` (Nemotron, Qwen3.5), which rotates
    the leading channels with frequencies over the rotary width only.
    """
    angles = int(zero_tail_factor * head_dim) // 2
    inv = 1.0 / (rope_theta ** (np.arange(0, 2 * angles, 2, dtype=np.float64) / head_dim))
    return np.concatenate([inv, np.zeros(head_dim // 2 - angles)])


def make_rope_cos_sin(
    positions: npt.ArrayLike,
    head_dim: int,
    rope_theta: float,
    zero_tail_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """RoPE cos/sin for one or more positions, x64-packed.

    positions is a single absolute position (decode), a sequence of them (prefill), or a
    (batch, n_positions) array giving each batched sequence its OWN positions (a
    left-padded batch: sequence b's real tokens start at cache slot pad_b, but their RoPE
    positions still start at 0). The result is (batch, n_positions, rope_pw, 64), with
    batch 1 for the unbatched forms. Half-rotation RoPE uses the head_dim/2 unique
    frequencies (applied to both halves); see `rope_inv_freq` for the zero-tail form.
    """
    if (head_dim // 2) % 64 != 0:
        raise ValueError(f"head_dim/2 must be a multiple of 64, got head_dim={head_dim}")
    pos = np.asarray(positions, dtype=np.float64)
    pos = pos.reshape(1, -1) if pos.ndim < 2 else pos
    if pos.ndim != 2:
        raise ValueError(f"positions must be scalar, 1-D or 2-D (batch, n); got {pos.shape}")
    batch, n = pos.shape
    inv_freq = rope_inv_freq(head_dim, rope_theta, zero_tail_factor)
    angles = pos[:, :, None] * inv_freq[None, None, :]
    rope_pw = (head_dim // 2) // 64
    cos = np.cos(angles).astype(np.float32).reshape(batch, n, rope_pw, 64)
    sin = np.sin(angles).astype(np.float32).reshape(batch, n, rope_pw, 64)
    return cos, sin


def make_causal_mask(
    positions: npt.ArrayLike,
    num_q_heads: int,
    context_len: int,
    dtype: npt.DTypeLike = np.float32,
) -> np.ndarray:
    """Additive causal mask for one or more query positions, x64-packed."""
    return make_batched_causal_mask(positions, 0, num_q_heads, context_len, dtype)


def make_batched_causal_mask(
    query_slots: npt.ArrayLike,
    pad_offsets: npt.ArrayLike,
    num_q_heads: int,
    context_len: int,
    dtype: npt.DTypeLike = np.float32,
    window: int | None = None,
    key_shifts: npt.ArrayLike | None = None,
) -> np.ndarray:
    """Causal + left-padding mask for a lockstep batch, x64-packed.

    ``query_slots`` are the absolute KV-cache slots this call's queries occupy.
    ``pad_offsets`` is the (batch,) left-pad width per sequence: sequence b's
    real tokens start at slot ``pad_offsets[b]``, so slots below it hold padding and are
    masked for every one of its queries

    The two lengths are independent axes of the result, and each is fixed by the graph
    rather than by the other:

    * ``len(query_slots)`` == the graph's query width: ``context_len`` for a full prefill,
      ``chunk_len`` for a prefill chunk, 1 for a decode step.
      Every slot must be < ``context_len``.
    * ``len(pad_offsets)`` == the compiled batch axis (``layout.pads``, which covers the
      filler lanes too, so it is ``batch_size`` and not ``layout.active``).

    Either may be a scalar, meaning a length of 1 (an unbatched single-position mask is a
    scalar slot with a scalar pad of 0 -- see :func:`make_causal_mask`).

    Result is (batch, num_q_heads, n_queries, context_len/64, 64): query at slot j of
    sequence b attends keys pad_offsets[b] <= k <= j. Pass ``num_q_heads=1`` to emit the
    head-broadcast form the multicore kernels declare. ``window`` narrows it to a sliding
    window: the query at slot j then attends only keys k > j - window.

    ``key_shifts`` (batch,) is where each sequence's KV sits relative to its query slots
    (`BatchLayout.key_shifts`): sequence b's key for slot j is at cache slot j + key_shifts[b],
    so every bound above moves by it.
    """
    if context_len % 64 != 0:
        raise ValueError(f"context_len must be a multiple of 64, got {context_len}")
    masked = -127 if np.dtype(dtype) == np.dtype(np.int8) else _MASK_NEG
    slots = np.atleast_1d(np.asarray(query_slots)).reshape(-1)
    pads = np.atleast_1d(np.asarray(pad_offsets)).reshape(-1)
    if slots.size and int(slots.max()) >= context_len:
        # Otherwise the causal bound k <= slot admits every key and the mask silently
        # stops masking, instead of failing where the bad slot came from.
        raise ValueError(
            f"query slots must be < context_len {context_len}, got max {int(slots.max())}"
        )
    keys = np.arange(context_len)
    shifts = np.zeros(pads.size, dtype=np.int64)
    if key_shifts is not None:
        shifts = np.broadcast_to(np.asarray(key_shifts, dtype=np.int64).reshape(-1), pads.size)
        if slots.size and int(slots.max() + shifts.max()) >= context_len:
            raise ValueError(f"shifted key slots must be < context_len {context_len}")
    # (batch, n_queries, context_len): the causal upper bound is each sequence's query slot
    # (moved by its key shift), the lower bound its pad width (moved likewise).
    upper = slots[None, :, None] + shifts[:, None, None]
    allowed = (keys[None, None, :] <= upper) & (
        keys[None, None, :] >= (pads + shifts)[:, None, None]
    )
    if window is not None:
        if int(window) < 1:
            raise ValueError(f"window must be >= 1 key, got {window}")
        allowed &= keys[None, None, :] > upper - int(window)
    rows = np.where(allowed, 0, masked).astype(dtype)
    mask = np.broadcast_to(rows[:, None, :, :], (pads.size, num_q_heads, slots.size, context_len))
    return np.ascontiguousarray(mask).reshape(
        pads.size, num_q_heads, slots.size, context_len // 64, 64
    )


@dataclass(frozen=True)
class BatchLayout:
    """How a set of prompts is laid out across a batched artifact's shared KV cache.

    A batched graph's calls carry every sequence at the same query slots, so the batch
    advances in LOCKSTEP: a sequence writes its KV at its slot (lane b of seq_pos), moved by
    its `key_shifts` entry when it has one. Prompts of different lengths are therefore
    LEFT-padded to a common width, ``padded_length``: real sequence b's tokens occupy slots
    ``pads[b] .. padded_length-1``, so every real sequence's last prompt token sits at slot
    ``padded_length-1`` and decode continues from ``padded_length`` for all of them at once.
    Note this is the span of the shared slot window, NOT any one prompt's token count --
    only an unpadded real sequence (``pads[b] == 0``) has ``len(prompts[b]) == padded_length``.

    The pad slots do hold real (garbage) KV, but :func:`make_batched_causal_mask` masks them
    out of every query, and each sequence's RoPE positions still start at 0 (see
    :meth:`positions`), so a padded sequence attends the keys and positions it has unbatched.
    It computes what it computes unbatched only when its keys also sit on the lanes they have
    unbatched (`key_shifts` from `aligned_keys`); otherwise a pad that moves its keys across a
    lane group rounds it differently (see below).

    ``prompts`` is always ``batch_size`` long: entries at or beyond ``active`` are
    single-token fillers, present only because the compiled graph has a fixed batch axis,
    and their outputs are discarded. A filler is not padded (its token sits at slot 0), so
    its lane's RoPE positions and mask rows depend on the call's slots alone: a batched
    artifact serving one request gets the same filler lanes whatever the prompt length.
    A real lane's inputs (its own embeddings, RoPE rows and mask rows) never read a filler's pad.

    ``base_slot`` is the absolute cache slot the window starts at. 0 is a fresh sequence.
    A non-zero value continues one the executor has already been fed -- an incremental
    chat turn -- so ``prompts`` are only that turn's delta and occupy slots ``base_slot ..
    end_slot-1``; each token's RoPE position is its absolute position in the conversation,
    which the slot already is. A continuation must be UNPADDED: the pad slots of a padded
    turn sit at different slots per row and would have to stay masked for every later
    turn, which one pad offset per row cannot express.

    ``key_shifts`` (empty: none) moves sequence b's KV to cache slot ``slot + key_shifts[b]``:
    its write index (lane b of seq_pos) and its mask bounds move, its query slots, embeddings
    and RoPE positions do not. `aligned_keys` sets them so every key sits at a slot congruent
    to its POSITION modulo 64, the lane it has unbatched: the attention op sums the softmax
    over the 64 lanes of a block in a fixed order, so a left pad that moved the keys to other
    lanes would round a padded sequence differently from the same prompt alone.
    """

    prompts: tuple[tuple[int, ...], ...]
    pads: tuple[int, ...]
    padded_length: int
    active: int
    base_slot: int = 0
    key_shifts: tuple[int, ...] = ()

    @classmethod
    def from_prompts(
        cls,
        prompts: Sequence[Sequence[int]],
        batch_size: int,
        base_slot: int = 0,
        min_length: int = 0,
    ) -> "BatchLayout":
        """Left-align a list of token-id sequences into a batch_size-wide lockstep batch.

        ``base_slot`` places the window at that cache slot instead of 0 (a continuation).
        ``min_length`` widens the window to at least that many slots by left-padding every real
        row further (see `DecoderLayerImplementation.lockstep_layout`); a filler stays unpadded.
        """
        seqs = [tuple(int(t) for t in p) for p in prompts]
        if not seqs:
            raise ValueError("need at least one prompt")
        if any(not s for s in seqs):
            raise ValueError("prompts must be non-empty (a prompt seeds the first decode step)")
        if len(seqs) > batch_size:
            raise ValueError(
                f"{len(seqs)} prompts exceed the artifact's compiled batch_size {batch_size}; "
                f"split them into several batches or rebuild with a larger --batch-size"
            )
        if base_slot < 0:
            raise ValueError(f"base_slot must be >= 0, got {base_slot}")
        active = len(seqs)
        seqs += [(0,)] * (batch_size - active)  # fillers: any valid id, output discarded
        padded_length = max(max(len(s) for s in seqs), int(min_length))
        # A filler's pad is 0 whatever the prompts, so its lane's inputs do not follow them.
        pads = tuple(padded_length - len(s) for s in seqs[:active]) + (0,) * (batch_size - active)
        if base_slot and any(pads[:active]):
            raise ValueError(
                f"a continuation from slot {base_slot} needs equal-length prompts, but these "
                f"would need left pads {pads}: a padded turn's pad slots would have to stay "
                f"masked for every later turn, which one pad offset per row cannot express"
            )
        return cls(
            prompts=tuple(seqs),
            pads=pads,
            padded_length=padded_length,
            active=active,
            base_slot=base_slot,
        )

    @property
    def batch_size(self) -> int:
        return len(self.prompts)

    @property
    def end_slot(self) -> int:
        """One past the window's last slot: where decode continues for every sequence."""
        return self.base_slot + self.padded_length

    @property
    def max_key_shift(self) -> int:
        """The most cache slots a real sequence's KV sits past its query slots (0: none)."""
        return max(self.key_shifts[: self.active], default=0)

    def aligned_keys(self) -> "BatchLayout":
        """This layout with each sequence's KV moved to the lane its tokens have unbatched:
        ``key_shifts[b] = -pads[b] mod 64`` (see the class docstring). A filler lane keeps its
        slots: its output is discarded. A fresh window only: a continuation is unpadded."""
        if self.base_slot:
            raise ValueError("aligned_keys is for a fresh window (base_slot 0)")
        shifts = tuple(-p % 64 if b < self.active else 0 for b, p in enumerate(self.pads))
        return dataclasses.replace(self, key_shifts=shifts)

    def write_slots(self, slot: int) -> list[int]:
        """Each sequence's KV write index for a call whose queries start at ``slot``."""
        return [slot + s for s in self.key_shifts] if self.key_shifts else [slot]

    @property
    def padded(self) -> bool:
        """Does any sequence carry a left pad (i.e. are the prompts ragged)?

        Prefill modes that replay the prompt through the DECODE graph can only run on an
        unpadded batch: replay feeds one shared slot per call, which is each sequence's
        own next token only when they all start at slot 0.
        """
        return any(self.pads[: self.active])

    def slot_live(self, slots: np.ndarray) -> np.ndarray:
        """(batch, n_slots) bool: does this sequence hold a real prompt token at that slot?

        False across the left pad and past the end of a (shorter) prompt. Callers ZERO the
        embedding of a dead slot rather than embedding the id-0 placeholder slot_ids
        reports, which is what the unbatched prefill/chunk inputs do when they right-pad --
        so a batch of one is bit-identical to driving unbatched.
        """
        slots = np.atleast_1d(np.asarray(slots)).reshape(-1)
        local = slots[None, :] - self.base_slot - np.asarray(self.pads)[:, None]
        lengths = np.array([len(s) for s in self.prompts])[:, None]
        return (local >= 0) & (local < lengths)

    def slot_token_ids(self, slots: np.ndarray) -> np.ndarray:
        """(batch, n_slots) token ids for the given absolute cache slots (0 where padding)."""
        slots = np.atleast_1d(np.asarray(slots)).reshape(-1)
        live = self.slot_live(slots)
        ids = np.zeros((self.batch_size, slots.size), dtype=np.int64)
        for b, (seq, pad) in enumerate(zip(self.prompts, self.pads)):
            local = slots - self.base_slot - pad
            ids[b, live[b]] = np.asarray(seq, dtype=np.int64)[local[live[b]]]
        return ids

    def positions(self, slots: np.ndarray) -> np.ndarray:
        """(batch, n_slots) per-sequence RoPE positions for the given absolute cache slots.

        Slot and position are decoupled by the left pad: sequence b's token at slot j is its
        (j - pads[b])'th of the conversation, so it gets that position and not j (a
        continuation's base_slot is already part of the absolute position). Pad slots clamp
        to 0 (their trig is unused -- the mask drops them)."""
        slots = np.atleast_1d(np.asarray(slots)).reshape(-1)
        return np.maximum(0, slots[None, :] - np.asarray(self.pads)[:, None])


class _HostParams(Mapping):
    """An artifact's host params, each read from the npz on first use: a run whose head is
    on the device never loads the host copy of the lm_head (2.5 GB for Qwen3.8-27B)."""

    def __init__(self, path: Path):
        self._npz, self._read = np.load(path), {}

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._read:
            self._read[name] = self._npz[name]
        return self._read[name]

    def __contains__(self, name) -> bool:
        return name in self._npz.files

    def __iter__(self):
        return iter(self._npz.files)

    def __len__(self) -> int:
        return len(self._npz.files)


_HOST_PARAMS_CACHE: dict[str, _HostParams] = {}
# Two first loads of one path must get one object: an overwritten one is no longer
# process-kept, yet a host-input cache entry built from it would keep it alive.
_HOST_PARAMS_LOCK = threading.Lock()


def is_process_host_params(host_params) -> bool:
    """Is this an object `load_host_params` keeps for the process (not a caller's own copy)?"""
    return any(host_params is kept for kept in tuple(_HOST_PARAMS_CACHE.values()))


def load_host_params(artifact_dir: Path, pipeline: dict) -> Mapping:
    """An artifact's host params (see _HostParams), memoized by path.

    Reused across warmup + timed generation + perplexity calls so each array is read
    once and downstream caches keyed by array identity (e.g. the fp32 lm_head weight)
    stay warm across calls. A fresh process / recompiled artifact reloads.
    Numpy only, so a run path that never builds needs no torch to load an artifact.
    """
    path = Path(artifact_dir) / pipeline["host_params"]
    with _HOST_PARAMS_LOCK:
        if str(path) not in _HOST_PARAMS_CACHE:
            _HOST_PARAMS_CACHE[str(path)] = _HostParams(path)
        return _HOST_PARAMS_CACHE[str(path)]
