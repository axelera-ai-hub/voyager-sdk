# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-27B: the same decoder as Qwen3.5, quantizable to the AxQ mixed format.

``Qwen/Qwen3.8-27B`` declares ``Qwen3_5ForConditionalGeneration`` / ``qwen3_5_text``
and differs from Qwen3.5-9B only in scale -- hidden 5120, intermediate 17408, 64
layers, 24 query heads over 4 KV heads, 48 DeltaNet value heads -- every one of which
``Qwen3_5Config.from_hf_dict`` already reads. Its config also carries
``output_gate_type: "swish"``, which transformers v5.8 reads nowhere; the attention
output gate is ``attn_output * sigmoid(gate)`` there exactly as it is here.

So there is no second reference model. What this module adds is the three things that
ARE specific to running a 27B under AxQ:

* **the 27B defaults** -- memory-mapped loading and bf16, because 26.9 G parameters in
  fp32 is 108 GB before the eager loader's staging copy doubles it, and even an eager
  bf16 load peaks at twice the model.
* **the precision policy** (``axq_policy``) -- which tensor gets which AxQ tier.
* **the quantize entry point**, which reuses Qwen3.5's SmoothQuant grouping.

MEMORY
======
27B bf16 is 54 GB against 62 GB of host RAM, so nothing here may hold two copies of
anything. ``low_memory`` loading maps the checkpoint instead of reading it; the AxQ
encoder rewrites each weight in place a band of output rows at a time; and the
quantized model replaces the mapping page by page as it goes rather than building a
second model beside it. The consequence to plan around is that quantization is
IRREVERSIBLE in the loaded model -- measure bf16 first, or in a separate process.

Two things that surprise people. The load itself is nearly free (3.8s, and a peak RSS
of 45 GB that is almost entirely evictable page cache) but the FIRST forward pays for
paging 54 GB off disk -- 104 seconds here for an 8-token prompt, all of it I/O. And
quantization does not shrink the torch model: it is fake quantization, so the weights
stay bf16 and the process still needs ~51 GB, now anonymous rather than mapped. The
bits reported by ``axq.size_report`` are what the DEVICE format costs, not what this
process does.
"""

from __future__ import annotations

import contextlib

import torch
from torch import nn

from ... import axq
from ...axq import AxQPolicy
from ...checkpoint import load_hf_safetensors, materialize_derived_buffers
from ...modules import RMSNorm, RotaryEmbedding
from ...quant import QuantLinear
from ..architecture import register_architecture
from ..qwen3_5.qwen3_5 import (
    Qwen3_5Architecture,
    Qwen3_5Config,
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLM,
    _quant_linear_kwargs,
    set_chunked_recurrence,
    smoothquant_groups,
)

REPO_ID = "Qwen/Qwen3.8-27B"

Qwen3_8Config = Qwen3_5Config


def axq_policy(*, smooth: bool = True) -> AxQPolicy:
    """The AxQ tier for every quantizable linear of Qwen3.8-27B.

    Read off the tensor roles that ``unsloth/Qwen3.8-27B-GGUF``'s UD-Q4_K_M promotes
    rather than off its per-layer picks. Those picks are imatrix-driven and mostly
    react to how heavy-tailed each tensor is -- which under ``_H`` is exactly the signal
    AxQ removes, since rotation makes every tensor quantise alike (AXQ_FORMAT.md,
    *Rotation*). What survives the translation is the part of the recipe that is about
    SENSITIVITY and holds across every layer:

    * ``attn_k`` / ``attn_v`` are never Q4_K in that build (Q5_K/Q6_K/Q8_0 only) -- a
      few KV channels feed every query head and every future token, so they carry
      leverage out of all proportion to their 0.62% of the parameters. AxQ8.
    * ``attn_output`` and the DeltaNet ``ssm_out`` are Q5_K/Q6_K throughout. AxQ6.
    * ``ssm_alpha`` / ``ssm_beta`` (the per-head decay and beta gates, 48 outputs each)
      are Q8_0. They are 0.09% of the model, so the tier is free; they also feed a
      recurrence whose error compounds over the sequence.
    * ``output.weight`` is Q6_K, which the mapping table sends to AxQ8: AxQ6 would be a
      regression on the one tensor the recipe most deliberately promoted.
    * everything else -- both MLPs, the query projection, and the DeltaNet input
      projections -- is the Q4_K/IQ4_XS bulk. AxQ4.

    ``smooth`` puts ``_S`` on the AxQ4 tier only, which is a measured rule rather than a
    derived one -- see below.

    MEASURED, on Qwen3.5-2B over the regression corpus (perplexity against a bf16
    baseline of 13.561, device-resident bits excluding the host embedding)::

        uniform AxQ4      4.50 bpw   werr 7.07%   ppl 15.234   +12.34%
        uniform AxQ4_H    4.50 bpw   werr 6.69%   ppl 14.820    +9.29%
        uniform AxQ4_HS   4.50 bpw   werr 6.64%   ppl 14.192    +4.66%
        mixed (no _S)     5.54 bpw   werr 4.69%   ppl 14.244    +5.04%
        mixed             5.54 bpw   werr 4.67%   ppl 14.148    +4.33%
        uniform AxQ6_H    5.75 bpw   werr 3.05%   ppl 13.755    +1.43%
        uniform AxQ8_H    8.00 bpw   werr 0.84%   ppl 13.595    +0.25%

    and ``_S`` added to each tier in isolation, plus to every tier of the mix::

        uniform AxQ6_HS   5.75 bpw   ppl 13.973   (AxQ6_H  13.755, _S costs 0.22)
        uniform AxQ8_HS   8.00 bpw   ppl 13.562   (AxQ8_H  13.595, _S gains 0.03)
        mixed, _S everywhere       ppl 14.370   (mixed   13.976, _S costs 0.39)

    Three things in there are worth reading carefully.

    ``_S`` is worth 0.63 perplexity at AxQ4, COSTS 0.22 at AxQ6, and is within noise at
    AxQ8 -- where AxQ8_HS lands on the bf16 baseline of 13.561 almost exactly. That is
    not monotonic in the tier, so the tempting story (``_S`` trades weight accuracy for
    activation accuracy, and only pays where the weight step is coarse) does not survive
    its own middle data point. What IS established is the rule: ``_S`` on AxQ4 and
    nowhere else, which also beats putting it everywhere in the mix by 0.39. Why AxQ6 is
    the worst case is unexplained and worth chasing before this generalises.

    ``_S`` is the largest single lever, bigger than the rotation, and it is nearly
    INVISIBLE in the weight error -- 6.69% to 6.64%, against 9.29% to 4.66% of
    perplexity. That is consistent with AXQ_FORMAT.md rather than contrary to it: every
    figure there is weight-space Frobenius, and what ``_S`` actually fixes is on the
    activation side, where that metric cannot see it. Do not tune ``_S`` on weight error.

    And the mix looks like a poor trade. It spends 23% more bits than ``uniform AxQ4_HS``
    to gain 0.04 perplexity, while ``uniform AxQ6_H`` spends 4% more than the mix and
    gains 0.39. On the 2B the role-based mix is well off the uniform frontier -- which is
    what the AxQ doctrine predicts, since rotation erases the distribution signal those
    GGUF roles partly encode. But the 2B is a bad witness: its ``lm_head`` is 27% of the
    device weights, so ``mixed`` spends most of its extra bits on one tensor, and the 2B
    ties that head so it is left in float here anyway. At 27B ``lm_head`` is 4.7% and the
    AxQ4 bulk is 82%. Re-measure there before treating the mix as settled.

    MEASURED ON THE 27B ITSELF, same corpus, 1024-token window::

        bf16                      51300 MB  16.00 bpw   ppl 3.3574
        mixed, bf16 embedding     17085 MB   5.33 bpw   ppl 3.3977  +1.20%  (0.33x)
        mixed, --embed AxQ4       15342 MB   4.79 bpw   ppl 3.3763  +0.56%  (0.30x)
        ... + --attention AxQ8    15342 MB   4.79 bpw   ppl 3.3739  +0.49%  (0.30x)

    ``--attention AxQ8`` is free: +0.56% to +0.49% is inside the noise of a 1024-token
    window. Isolated on the 2B over 8184 tokens of WikiText-2 test, where the noise floor
    is low enough to read, bf16 attention scores 15.554, AxQ8 15.545 and AxQ8_H 15.550 --
    a 0.06% spread. The rotation buys nothing there, for the reason AXQ_FORMAT.md gives
    under *Rotation*: attention tensors at int8 are neither coarsely quantised nor
    heavy-tailed. On the 511-token regression corpus the same comparison had AxQ8
    *beating* bf16 by 0.48%, which was pure sample noise -- anything under about half a
    percent on that corpus is unmeasurable, which is also the floor under every row above.

    The two mixed rows also differ in calibration -- 4096 contiguous WikiText tokens
    against 15872 across the standard mix -- and that, not the embedding, is what moved
    the perplexity: quantising the embedding should cost accuracy, and the run got better
    anyway. Weight error saw almost none of it (AxQ8_HS 0.99% -> 0.97%).

        weight error   AxQ4_HS 6.71% (304 tensors)   AxQ6_H 3.13% (64)
                       AxQ8_HS 0.99% (128)           AxQ8_H  0.87% (lm_head)

    The tier errors reproduce AXQ_FORMAT.md's 6.66 / 3.07 / 0.89% on 497 real tensors,
    and the SPREAD is the point: 6.71-6.78% across 304 tensors of widely varying
    kurtosis, which is the rotation's central claim holding at scale.

    The two AxQ8 rows differ only in ``_S``, so they price the group-consistency rule
    directly: 0.87% -> 0.99% of weight error on the 128 tensors that carry ``_S`` only
    because they share an activation with an AxQ4 member. Not free, but small, and the
    2B tier sweep puts the end-to-end effect at AxQ8 within noise.

    Note how much better this is than the 2B: +1.20% against +4.33% at a comparable bpw.
    Bits go further on a bigger model, which also shrinks the headroom the uniform
    frontier had over the mix on the 2B -- but no uniform 27B run has been done, so
    whether the mix is on the frontier HERE is still open.

    One number moved when the group-consistency rule above went in: ``mixed`` was 13.976
    before ``_S`` was forced to follow group boundaries. That earlier figure came from a
    policy the device cannot run, so the honest cost of making it runnable is 0.17
    perplexity, and 13.976 should not be quoted.

    The embedding is not listed here because it is not a matmul: a gather has no
    reduction axis for ``S`` to factor out of, no activation to carry a matching
    rotation, and no int8 product for the code to fold into. Quantizing it is a separate
    knob (``axq_eval --embed``) that names the table in the encoder's format map and
    changes no module -- there is no runtime contract to restore.

    Whether to use it: measured on the 27B table, AxQ4 6.736%, AxQ6 3.105%, AxQ8 0.886%,
    which is the same as the matmul weights get. Use it WITHOUT ``_H``: the table's
    kurtosis is 3.4, near-Gaussian, so rotation is worth 0.017 points (6.736 -> 6.719)
    and there is nothing for it to fix. Per-row absmax spans 11.7x, which is what the
    per-row scale is for. The GGUF recipe gives ``token_embd`` Q4_K while promoting
    ``output.weight`` to Q6_K, so it too treats the input table as bulk and the output
    head as sensitive.

    It changes the size story: 17085 MB (5.33 bpw) with the table in bf16, 15342 MB
    (4.79 bpw) with it at AxQ4 -- which is BELOW the UD-Q4_K_M GGUF's 15698 MiB rather
    than above it, and removes the footnote where our total counted an embedding at 16
    bpw against theirs at 4.5. The saving lands in the packed artifact and in host RAM,
    not in device DDR: ``export_host_io`` keeps this table on the host.

    Nothing here is specific to the 27B beyond the justification: every rule keys off a
    module name the whole Qwen3.5 family shares, so the same policy applies unchanged to
    the 9B and the 2B (which is where it is exercised in the tests).
    """
    # _S is a GROUP property, not a per-tensor one: smoothquant_groups puts q/k/v in one
    # group and the four DeltaNet input projections in another precisely because the
    # device quantises that shared activation ONCE and reuses the int8 for all of them.
    # A policy that smooths q_proj but not k_proj/v_proj splits that group -- so k/v and
    # in_proj_a/b follow the AxQ4 members of their group into _S even though their own
    # tier does not want it. Measured harmless: AxQ8_HS matched AxQ8_H on the 2B (13.562
    # vs 13.595). o_proj / out_proj / lm_head are singleton groups and stay unsmoothed,
    # which is where the AxQ6 _S penalty would otherwise land. axq.validate_smoothing
    # enforces this.
    bulk = "AxQ4_HS" if smooth else "AxQ4_H"
    grouped8 = "AxQ8_HS" if smooth else "AxQ8_H"
    return AxQPolicy(
        [
            (r"\.k_proj$", grouped8),
            (r"\.v_proj$", grouped8),
            (r"\.in_proj_a$", grouped8),
            (r"\.in_proj_b$", grouped8),
            (r"^lm_head$", "AxQ8_H"),
            (r"\.o_proj$", "AxQ6_H"),
            (r"\.out_proj$", "AxQ6_H"),
            (r".", bulk),
        ]
    )


class Qwen3_8ForCausalLM(Qwen3_5ForCausalLM):
    """Qwen3.5's decoder at the 27B config, loaded so it fits.

    Only ``from_pretrained`` differs: it defaults to the 27B repo, to memory-mapped
    loading, to bf16 and to the chunked DeltaNet prefill, and it turns on the
    quantizable-linear flags AxQ needs -- every projection AxQ covers has to be a
    ``QuantLinear`` before ``convert_to_axq`` can find it. The DeltaNet's depthwise conv
    and the softmax are left in float: AxQ is a weight format for the IMC, and covers
    neither.
    """

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = REPO_ID,
        *,
        dtype: torch.dtype | None = torch.bfloat16,
        device: str | torch.device = "cpu",
        low_memory: bool | None = None,
        **config_overrides,
    ) -> Qwen3_8ForCausalLM:
        # Memory-mapped loading is what makes the 27B loadable at all, but it is CPU-only,
        # and this class also serves the small Qwen3.5 checkpoints -- which calibrate on a
        # GPU when there is one. Default it to the device rather than to the 27B's need; an
        # explicit True on a GPU still raises rather than silently falling back.
        if low_memory is None:
            low_memory = not str(device).startswith("cuda")
        config_overrides.setdefault("quantize_linear_attention", True)
        config_overrides.setdefault("quantize_lm_head", True)
        config_overrides.setdefault("quantize_conv", False)
        config_overrides.setdefault("quantize_attention", False)
        model = super().from_pretrained(
            repo_id, dtype=dtype, device=device, low_memory=low_memory, **config_overrides
        )
        # 64 layers x 48 DeltaNet heads: the sequential scan is ~4s per 1024-token
        # forward that the chunked one does not spend, on every calibration window.
        set_chunked_recurrence(model, True)
        return model


class Qwen3_8MTP(nn.Module):
    """The checkpoint's MTP module (``mtp.*``): ``fc`` of the normed [embedding of token t+1;
    target post-final-norm hidden at t], one gated attention layer, its own final norm. The
    head is the target's. ``fc`` is held as its two halves, the way the device runs it."""

    def __init__(self, config: Qwen3_8Config) -> None:
        super().__init__()
        h, eps, kw = config.hidden_size, config.rms_norm_eps, _quant_linear_kwargs(config)
        self.pre_fc_norm_embedding = RMSNorm(h, eps=eps)
        self.pre_fc_norm_hidden = RMSNorm(h, eps=eps)
        self.fc_e, self.fc_h = QuantLinear(h, h, **kw), QuantLinear(h, h, **kw)
        self.layer = Qwen3_5DecoderLayer(config, config.full_attention_interval - 1)
        self.norm = RMSNorm(h, eps=eps)
        self.rotary_emb = RotaryEmbedding(
            config.rotary_dim, config.max_position_embeddings, config.rope_theta
        )

    @classmethod
    def from_pretrained(cls, repo_id: str, config: Qwen3_8Config) -> Qwen3_8MTP | None:
        """fp32 (it is small), or None when the checkpoint ships no MTP."""
        st = load_hf_safetensors(repo_id, key_filter=lambda k: k.startswith("mtp."))
        if not st:
            return None
        with torch.device("meta"):
            mtp = cls(config)
        fc = st.pop("mtp.fc.weight")
        st = {k.removeprefix("mtp.").replace("layers.0.", "layer.", 1): v for k, v in st.items()}
        st["fc_e.weight"], st["fc_h.weight"] = fc.split(config.hidden_size, dim=1)
        norms = {n for n, m in mtp.named_modules() if isinstance(m, RMSNorm)}
        st = {k: v + 1.0 if k.removesuffix(".weight") in norms else v for k, v in st.items()}
        missing, unexpected = mtp.load_state_dict(st, strict=False, assign=True)
        missing = set(missing) & dict(mtp.named_parameters()).keys()
        if unexpected or missing:
            raise RuntimeError(f"MTP checkpoint mismatch: {unexpected or sorted(missing)}")
        materialize_derived_buffers(mtp)
        return mtp.eval()

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        embeds, hidden = inputs  # [b, n, hidden] each, row i pairs token i+1 with hidden i
        x = self.fc_e(self.pre_fc_norm_embedding(embeds)) + self.fc_h(
            self.pre_fc_norm_hidden(hidden)
        )
        n = x.shape[1]
        cos, sin = self.rotary_emb(torch.arange(n, device=x.device)[None])
        mask = torch.full((n, n), torch.finfo(x.dtype).min, dtype=x.dtype, device=x.device)
        return self.norm(self.layer(x, cos, sin, torch.triu(mask, 1)[None, None]))


@contextlib.contextmanager
def _first_outputs(module: nn.Module, n: int):
    """The outputs of ``module``'s first ``n`` forwards."""
    outs: list = []

    def keep(_module, _args, out):
        if len(outs) < n:
            outs.append(out.detach())

    handle = module.register_forward_hook(keep)
    try:
        yield outs
    finally:
        handle.remove()


def quantize_model_axq(
    model: torch.nn.Module,
    calibration=None,
    *,
    policy: AxQPolicy | None = None,
    smooth_alpha: float = 0.8,
    gptq: bool = False,
    hessian_device=None,
    hessian_dtype="float32",
    hessian_dir=None,
    hessian_exclude=None,
    progress=None,
) -> dict[str, float]:
    """Convert, smooth and AxQ-quantize a Qwen3.8 model in place.

    Returns each layer's relative Frobenius weight error.

    ``calibration`` is needed only when the policy asks for ``_S``; it is an iterable of
    input_ids batches, run once in OBSERVE mode to collect the per-input-channel
    activation maxima. Reuses Qwen3.5's SmoothQuant grouping, which is what keeps the
    linears that share an input (q/k/v, gate/up, the four DeltaNet input projections)
    on one smoothing factor -- the device quantises that shared input once.
    """
    return axq.quantize_model_axq(
        model,
        calibration,
        policy=policy if policy is not None else axq_policy(),
        groups_fn=smoothquant_groups,
        smooth_alpha=smooth_alpha,
        gptq=gptq,
        hessian_device=hessian_device,
        hessian_dtype=hessian_dtype,
        hessian_dir=hessian_dir,
        hessian_exclude=hessian_exclude,
        progress=progress,
    )


class Qwen3_8Architecture(Qwen3_5Architecture):
    """Qwen3.5's architecture with the 27B's loading defaults and the AxQ quantizer.

    ``quantize`` here is AxQ, not W8A8 -- the whole point of the model -- so a caller
    that wants the W8A8 reference for comparison should use the ``qwen3.5``
    architecture against this repo id instead.
    """

    name = "qwen3.8"

    def load_pretrained(self, repo_id=REPO_ID, **kwargs):
        return Qwen3_8ForCausalLM.from_pretrained(repo_id, **kwargs)

    def quantize(
        self,
        model,
        calibration,
        *,
        smooth_alpha=0.8,
        qk_alpha=0.5,
        gptq=True,
        hessian_device=None,
        hessian_dtype="float32",
    ):
        quantize_model_axq(model, calibration, smooth_alpha=smooth_alpha)


class Qwen3_8AxQ8Architecture(Qwen3_8Architecture):
    """Qwen3.8's loader with a UNIFORM AxQ8 policy, which is what the device kernels do.

    The mixed policy above is the format's headline, but the two AxQ decoder layers pack
    every projection as a RAW tier: a coded tier needs a device unpack they do not have,
    and the fused projections cannot even concatenate a 4-bit packed tensor with an 8-bit
    one (their packed K axis differs by 2x -- ``pack_axq_qkv`` fails outright). Until the
    kernels grow the coded-tier unpack, a bundle they can consume has to be uniform.

    ``_H`` and not ``_HS``. ``_S`` is worth 0.03 perplexity at AxQ8 -- 13.562 against
    13.595, i.e. noise, and the one tier where the measured table says it does not pay --
    while it would need the reciprocal folded into the ACTIVATION side of every fused
    site, including o_proj's and down_proj's, whose activations are produced inside the
    kernel and have no host-side norm to fold into.
    """

    name = "qwen3.8-axq8"

    def load_pretrained(self, repo_id=REPO_ID, **kwargs):
        """The target, and the checkpoint's MTP drafter as ``model.mtp`` when it ships one."""
        model = super().load_pretrained(repo_id, **kwargs)
        mtp = Qwen3_8MTP.from_pretrained(repo_id, model.config)
        if mtp is not None:
            model.mtp = mtp.to(model.lm_head.weight.device)
        return model

    def export_host_io(self, model):
        host = super().export_host_io(model)
        if hasattr(model, "mtp"):
            host["mtp_norm_weight"] = model.mtp.norm.weight.detach().cpu().float().numpy()
        return host

    def quantize(
        self,
        model,
        calibration,
        *,
        smooth_alpha=0.8,
        qk_alpha=0.5,
        gptq=True,
        hessian_device=None,
        hessian_dtype="float32",
        hessian_dir=None,
        hessian_exclude=None,
    ):
        """The target, then its MTP on the target's float post-norm hiddens of the same
        calibration pass (the drafter's input), both GPTQ AxQ8_H."""
        from ...modules import enable_p255, enable_per_channel_v, enable_v_centring

        # BEFORE calibration: it replaces the V observer, and refuses once that observer
        # has seen data. axq_sdpa requires a per-channel output dequant and raises on a
        # 1-block one -- but the layer binder has to give the operand head_dim blocks
        # regardless, so a per-TENSOR calibration would pass that guard as a broadcast
        # vector and silently forfeit the ~48% of the V residual it exists to protect.
        enable_per_channel_v(model)
        # V about its per-head channel mean, with the scale refitted on the centred tensor.
        # A basis change, exact for any mu, so it is safe to fix before the first token --
        # which a write-once KV cache requires. It is also what makes the 255 grid below
        # survive float18: uncentred, that correction costs 19%.
        enable_v_centring(model)
        # The unsigned 255 grid for P. +75% on a whole decode layer at ctx 512 (0.0125
        # against 0.0219), for no measurable time.
        enable_p255(model)
        # GPTQ, not round-to-nearest: worth 13-31% on a full MLP including the int8
        # activations, for calibration work that is already being done here. encode()
        # rotates the Hessian into the weight basis itself -- an unrotated one inverts
        # every result.
        kw = dict(
            smooth_alpha=smooth_alpha,
            gptq=gptq,
            hessian_device=hessian_device,
            hessian_dtype=hessian_dtype,
            hessian_dir=hessian_dir,
            hessian_exclude=hessian_exclude,
        )
        calibration = list(calibration)
        mtp = getattr(model, "mtp", None)
        with _first_outputs(model.model, len(calibration) if mtp is not None else 0) as hidden:
            quantize_model_axq(
                model, calibration, policy=AxQPolicy([(r"^mtp\.", None), (".", "AxQ8_H")]), **kw
            )
        if mtp is not None:
            with torch.no_grad():
                pairs = [
                    (model.model.embed_tokens(ids[:, 1:]).float(), h[:, :-1].float())
                    for ids, h in zip(calibration, hidden)
                ]
            quantize_model_axq(mtp, pairs, policy=AxQPolicy([(".", "AxQ8_H")]), **kw)


register_architecture(Qwen3_8Architecture())
register_architecture(Qwen3_8AxQ8Architecture())
