# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""The build+run config a decoder-only model in this family declares.

Moved out of :mod:`model_axscript.llm.generate` and re-exported from it, so the name every
caller already imports keeps working while the class itself costs nothing to read. The
orchestrator imports torch, safetensors and the compiler at module scope; this class is
plain data, and every text model's ``make_config`` returns it. Asking a model what it
declares -- the front door refusing an unmeasured ``--seq-len``, a ``--help`` printing the
sizes, the core count a generation implies -- was pulling in the whole numerical stack to
read a dataclass, which is also why it could not be read at all in an env without one.

Stdlib only, therefore, exactly as ``vlm/shared/config.py`` is for the vision-language family: the two
families' configs are now symmetric in what they cost to import as well as in what they
declare.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

from model_axscript.shared.hardware import (
    CORES_PER_GENERATION,
    DEFAULT_CAL_THREADS,
    default_cal_device,
)


def prefill_rung_widths(config) -> tuple[int, ...]:
    """The `prefill_widths` a build compiles as width rungs (`prefill_r<W>`), narrowest first.

    Only the widths narrower than the build's own prefill graph (the chunk, else the whole
    context), and only beside a lockstep prefill graph: a split build prefills each row through
    its per-row graphs, which `SplitBatchDriver` drives without a width plan. A build config
    without phases or widths reads as having none.
    """
    widths = getattr(config, "prefill_widths", ())
    phases = getattr(config, "phases", None) or ()
    if not widths or "prefill" not in phases or getattr(config, "split_batch", False):
        return ()
    widest = getattr(config, "chunk_len", None) or config.context_len
    return tuple(sorted({int(w) for w in widths if w < widest}))


#: The architectures whose builds clip the down_proj input by default, each because it was
#: measured to help: on qwen3 the int8 model stops after its answer again (qwen3-0.6b GSM8K
#: run-on 155 -> 31, KL to fp32 lower on GSM8K text and WikiText; qwen3-1.7b KL lower too).
#: Every other family is off by default: on the card the clip raised lfm2.5-350m's WikiText
#: perplexity from 11.74 to 13.51 (fp32 11.91), so lfm2 and lfm3 stay off although host KL
#: was lower; qwen3.5 got worse KL, llama-3.2-3b got worse card KL and llama never had the
#: stop defect, and the VLM text decoders are unmeasured with the VLM calibration mix. A
#: family is forced on with GenerationConfig.clip_down_proj=True (--clip-down-proj).
CLIP_DOWN_PROJ_ON_BY_DEFAULT = frozenset({"qwen3"})


def clip_down_proj_enabled(architecture: str, setting: bool | None) -> bool:
    """Whether a build of ``architecture`` clips the down_proj input: ``setting`` when given
    (GenerationConfig.clip_down_proj), else the architecture's declared default."""
    return architecture in CLIP_DOWN_PROJ_ON_BY_DEFAULT if setting is None else bool(setting)


#: The checkpoints whose int8 build runs the softmax weights as two int8 planes
#: (GenerationConfig.two_plane_softmax) and quantizes the down_proj input per token
#: (GenerationConfig.per_token_down_proj) by default, with the down_proj clip off, each with
#: the core count its card measurement was made at. A build at another core count, on a
#: generation whose kernel runs neither, or from other weights (--weights, even a local copy
#: of a listed checkpoint) keeps the earlier recipe unless the flags ask for these. A
#: checkpoint is listed only after its own card measurement against the clip build.
TWO_PLANE_PER_TOKEN_ON_BY_DEFAULT = {"Qwen/Qwen3-0.6B": 4, "Qwen/Qwen3-1.7B": 4}


def _on_by_default(config, generations: str) -> bool:
    """Whether ``config``'s checkpoint is in TWO_PLANE_PER_TOKEN_ON_BY_DEFAULT at its measured
    core count and its implementation runs the option (``generations`` names its generation
    set) on this generation: another generation keeps the plain kernel instead of refusing
    the build. An unset generation is OMEGA, as the compile takes it."""
    cores = TWO_PLANE_PER_TOKEN_ON_BY_DEFAULT.get(getattr(config, "repo_id", None))
    if cores is None or getattr(config, "num_cores", None) != cores:
        return False
    from ..implementation import get_implementation

    implementation = get_implementation(config.implementation)
    generation = str(getattr(config, "generation", None) or "OMEGA").upper()
    return generation in getattr(implementation, generations)


def two_plane_softmax_enabled(config) -> bool:
    """Whether ``config``'s build runs the two-plane softmax weights: its
    GenerationConfig.two_plane_softmax when set, else the checkpoint's default."""
    setting = getattr(config, "two_plane_softmax", None)
    if setting is None:
        return _on_by_default(config, "two_plane_softmax_generations")
    return bool(setting)


def per_token_down_proj_enabled(config) -> bool:
    """Whether ``config``'s build quantizes the down_proj input per token: its
    GenerationConfig.per_token_down_proj when set, else the checkpoint's default."""
    setting = getattr(config, "per_token_down_proj", None)
    if setting is None:
        return _on_by_default(config, "per_token_down_proj_generations")
    return bool(setting)


def clip_down_proj_setting(config) -> bool | None:
    """GenerationConfig.clip_down_proj as the clip resolvers take it: unset, the clip is off
    for a per-token build, whose row scale replaces the static range the clip narrows."""
    setting = getattr(config, "clip_down_proj", None)
    if setting is None and per_token_down_proj_enabled(config):
        return False
    return setting


@dataclass
class GenerationConfig:
    """Build + run config for one LLM artifact (defaults: Qwen3-0.6B on Metis)."""

    implementation: str = "qwen3-metis"
    repo_id: str = "Qwen/Qwen3-0.6B"
    target: str = "device"  # "device" (real Metis) or "sim" (AICORE_SIM)
    # torch device for the reference model: load + calibration/quantization and the
    # fake-quant perplexity forwards run here ("cpu", "cuda", "cuda:0", ...). Distinct
    # from target (the Metis/sim backend the compiled artifact runs on); the export
    # pulls every tensor back to the host, so the artifact is identical either way.
    device: str = "cpu"
    # The torch device for PTQ CALIBRATION only, separate from `device` (the reference
    # and eval device) and from the Metis run device. A GPU accelerates calibration and
    # nothing else, since the ALTO compile and export always run on CPU. That is what
    # lets the build complete on a host with no AIPU.
    #
    # Empty means "pick one": CUDA when it is available, else CPU. Resolved in
    # __post_init__ so every consumer sees a concrete device. Leaving it empty and
    # resolving at each use site would let one path fall back while another raised.
    cal_device: str = ""
    # torch threads calibration runs on. Fixed, because the count changes the calibrated
    # weights (see shared.hardware.DEFAULT_CAL_THREADS); `--cal-threads N` names another.
    cal_threads: int = DEFAULT_CAL_THREADS
    artifact_dir: Path = Path("build/qwen3-0.6b")  # holds model.json + blobs + host_params
    # Compiled KV-cache capacity (prompt + generated tokens). 1024 is the smallest size
    # any card ships and the cheapest to run: the prefill attention mask is QUADRATIC in
    # this value (measured on LFM2-700M: 96 MiB at 1024 against 1536 MiB at 4096), so a
    # larger default would let a config that forgets to set it compile a size that no
    # longer fits a 4GB part -- and that fails as a device hang at prefill minutes in,
    # not as a compile error. Every shipped card overrides this explicitly.
    context_len: int = 1024
    # The context lengths this model has been measured at on chip. `context_len` must be
    # one of them: the KV cache and the prefill kernel are sized from it, and an unmeasured
    # size fails as a device hang at prefill rather than a compile error, so the set is
    # declared instead of left open. Widen it only after measuring on the target part -
    # the ceiling is AIPU DRAM, so a 16GB part admits sizes a 4GB part does not.
    # This set decides which sizes a model card must carry evidence for; filing that
    # evidence is a separate step.
    # None => just the size being compiled, so a config that states one size does not have
    # to state it twice and cannot contradict itself. A card that ships several measured
    # sizes lists them all; that list, not this fallback, is what a report owes evidence for.
    supported_context_lens: tuple[int, ...] | None = None
    # Device-kernel phases to compile. With a prefill graph present, the prompt is
    # ingested in one call; set ("decode",) to skip the (large at big context_len)
    # prefill kernel and prefill by replaying the decode graph instead.
    phases: tuple[str, ...] = ("prefill", "decode")
    # Chunked prefill: compile the prefill graph for chunk_len query positions (not the full
    # context_len) and ingest the prompt in chunk_len-token chunks, threading the recurrent/conv/KV
    # state across chunks. Bounds the sequential-recurrence program size + compile time regardless
    # of context_len. None => single full-context prefill call.
    chunk_len: int | None = None
    # The per-context chunk widths, positionally aligned with `supported_context_lens`: entry i
    # is the chunk this model prefills `supported_context_lens[i]` in. One chunk cannot serve a
    # whole declared set once that set spans a wide range -- the prefill graph is compiled for
    # chunk_len query positions, so a chunk LARGER than the context it runs at is not a slower
    # build but an impossible one, and a card declaring 128 alongside 4096 has no single value
    # that is legal at both ends. Stated as a list rather than derived (say, min(chunk, context))
    # because the right width at each size is a kernel property measured per model: Qwen3.5's
    # gated-DeltaNet needs a multiple of 128 and overflows L1 above it, where the dense-attention
    # cards run 1024 happily at 4096.
    #
    # None => `chunk_len` is used at every size, which is what a config declaring ONE size means
    # and what the `--chunk-len` front door passes. When it IS set it WINS over `chunk_len`:
    # `context_len` moves (a `--seq-len`, a context sweep, an artifact read back off disk) and the
    # chunk has to move with it, so the resolved value is derived from the pair at every
    # construction rather than pinned once by whoever built the config first.
    chunk_lens: tuple[int, ...] | None = None
    # Prefill width rungs: the prefill graph compiled again for each of these query widths
    # (`prefill_r<W>`), so a prompt shorter than the prefill graph runs a narrow call (see
    # `DecoderLayerImplementation.select_prefill`). Only widths below the prefill graph's own
    # (`chunk_len`, else `context_len`) are compiled, so one tuple serves every declared size.
    # Every graph costs AI-core code memory: an LFM3 artifact links at most four.
    prefill_widths: tuple[int, ...] = ()
    # Compile several attention spans ("buckets") into this one artifact, so a decode step or
    # a prefill only attends over the shortest bucket that covers the longest live sequence,
    # instead of every graph reading the full context_len. Each entry names a
    # `prefill_ctx{C}`/`decode_ctx{C}` graph pair (see shared/artifact_contract.py's naming
    # helpers); the widest one keeps the bare `prefill`/`decode` names for backwards compatibility
    # and so that every artifact always contains a full graph without the bucket indicator.
    # Interaction with chunk_len: When there is prefill chunking, the chunk length is clamped
    # such that it does not exceed the context bucket, example:
    # For context_buckets: [256, 512, 1024], and chunk_len=512,
    # the derived chunk lengths are [256, 512, 512]
    # None (or a single entry) means no ladder: one full-context bucket, read through
    # `resolved_context_buckets`, which follows `context_len`. A ladder is stated for ONE
    # context_len and must end at it: code that moves `context_len` on a config that has one
    # moves the ladder too (`context_buckets_for`), or the config refuses it.
    context_buckets: tuple[int, ...] | None = None
    # Whether prefill supports context buckets in addition to decode
    # Set to false to avoid multiplying the number of graphs and overloading the program memory
    # False compiles prefill at the full context length only
    bucket_prefill: bool = True
    # Run the lm_head on the DEVICE as an int8 vocab projection instead of the host fp16 gemv.
    # Quantizes the head into the bundle (so it changes the quant cache key) and compiles one
    # extra decode-width graph, at the cost of vocab*hidden bytes of device DDR. Cards leave it
    # False (their goldens use the host head); the build CLIs set it via
    # `build.resolve_device_lm_head`. True on an implementation without one is an error.
    device_lm_head: bool = False
    #: GPTQ the AxQ weights rather than round-to-nearest. False builds the RTN control
    #: that showed GPTQ is not the stop-token cause.
    gptq: bool = True
    #: Where GPTQ accumulates its per-layer X^T X. None = the calibration device.
    hessian_device: str | None = None
    #: What those sums are parked in. bfloat16 halves their residency (31.6 GiB -> 12.0 at
    #: the 9B, with the input grouping) and keeps fp32's range; float16 overflows.
    hessian_dtype: str = "float32"
    #: Park the fp32 sums in memory-mapped files here (~101 GB on the 27B; bf16 is too coarse).
    hessian_dir: str | None = None
    # Sequences the compiled prefill / decode graphs each process per call. 1 (default) is the
    # unbatched artifact. Batching improves the overall throughput of decode since it is
    # bottlenecked by loading the weights from DDR: at batch > 1 the weight load is amortized
    # over several sequences, raising total throughput at the cost of per-user latency. The two
    # may differ (a split build): every persistent state tensor is then allocated at
    # decode_batch_size rows, and prefill runs one row at a time through per-row
    # `prefill_slot{row}` graphs, so a split build's prefill_batch_size must be 1.
    prefill_batch_size: int = 1
    decode_batch_size: int = 1
    # Number of AIPU cores to compile the layer for. >1 distributes the attention
    # heads of the (core) SDPA op across cores (see scaled_dot_product_attention's
    # cores arg); it also sets AltoConfig.num_cores so the system is configured with
    # that many cores. Other ops run on core 0; only multicore-aware ops (SDPA) shard.
    # 1 (default) = single-core, unchanged behaviour.
    num_cores: int = 1
    # Fraction of device memory the compile may use -> AltoConfig.resources, which scales
    # the L2 budget: (MEMORY_SIZES[generation][L2] - L2_RESERVED_SIZE) * resources.
    # It must match the share the RUNTIME will actually be given, because the driver
    # partitions L2 statically into NUM_AI_CORES equal windows and hands a context
    # `num_sub_devices` of them (libaxldev `axl_dev_config_ctx`), while the reservation
    # is derived from the artifact (`shared/runtime.py::required_cores`). So the honest
    # value is cores_the_artifact_spans / NUM_AI_CORES: 1.0 for a build that spans the
    # whole chip, 0.25 for a single-core build on OMEGA's four AI cores. Left at 1.0 a
    # single-core build is compiled against ~30.8 MB of L2 but loaded into ~8 MB, and the
    # mismatch surfaces only on the device, as a memory-pool failure at model load.
    # AltoConfig refuses num_cores / NUM_AI_CORES > resources, so lower it with num_cores.
    resources: float = 1.0
    # HardwareGeneration name -> AltoConfig.generation. OMEGA (default) or EUROPA.
    generation: str = "OMEGA"
    # Fields a build for another generation sets, when the card's own values are one part's:
    # {"EUROPA": {"implementation": "qwen3.5-europa-multicore", "phases": ("prefill",)}}.
    # `--generation` applies them, so a card states its kernel per part instead of a caller
    # overriding it by hand.
    generation_overrides: dict[str, dict] = field(default_factory=dict)
    # Lower the device kernels via ControlIR instead of ATEX (device target only).
    target_control_ir: bool = False
    # Run the whole eval as a dependency graph: overlap the (CPU) device codegen with the (GPU)
    # calibration + run the per-(kind,phase) codegens in parallel, and let metrics that don't
    # need the device artifact (perplexity) score concurrently with the build. Also folds the
    # LUT-range recording into the calibration passes. Quant-independent codegen makes this safe;
    # off by default.
    parallel: bool = False
    #: Codegen compiles to run at once under `parallel`. Each is a spawn process holding a whole
    #: kernel compile, alongside the calibration process holding the fp32 reference, so a big
    #: model can exhaust host memory before it exhausts cores. 1 keeps the recorder folding (the
    #: halved calibration passes) and compiles one kernel at a time.
    codegen_jobs: int = 4
    # Override the layer kernel's buffer-promotion default (PromoteBuffers -> L2). None keeps the
    # kernel's default; False forces it off (e.g. large models where L2 promotion overflows).
    enable_buffer_promotion: bool | None = None
    # Override the layer kernel's datapath-fusion default (DatapathFusion pass). None keeps the
    # kernel's default (off for every kind that has not verified fusion on its op chain); True
    # forces it on everywhere, False off -- for A/B-ing the pass without editing kernels.
    enable_datapath_fusion: bool | None = None
    # Profile every compilation pass (time + host RSS) -> pass_profile.json +
    # host_memory_timeline.jsonl per compiled (kind, phase) dir. Off by default.
    emit_compilation_profile: bool = False
    # None caps generation only at what the context can still hold.
    max_new_tokens: int | None = 256
    # Generate max_new_tokens whatever the model samples, instead of stopping at an end of
    # sequence: a benchmark at a fixed output length. A run-time knob, never a build one.
    ignore_eos: bool = False
    temperature: float = 0.0  # 0 => greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 => the whole vocabulary
    # The seed prompt a `run` / `benchmark` uses when the caller names none. A run-time
    # knob like the two above, not a build one: it never reaches the compiler, and the
    # artifact is identical whatever it says.
    #
    # DECLARED ONCE HERE for every path that holds a `GenerationConfig`: the front door,
    # the zoo's `benchmark` bridge, the context sweep, `evaluation/metrics.EvalContext` and
    # `evaluation/benchmark.benchmark_implementations`. They each carried their own copy of
    # this string with no gate holding them together, so an override here reached some of
    # them and not others -- two `ttft_ms` numbers under one name.
    #
    # ONE PATH READS THIS FIELD AND STILL CANNOT SEE AN OVERRIDE.
    # `models/smolvlm2/benchmark.measure_text` resolves its seed through
    # `EvalContext.perf_prompt`, so it does reach this default -- but the `GenerationConfig`
    # it reads is built from the ARTIFACT'S MANIFEST (implementation, repo_id, context_len,
    # chunk_len) rather than from the model's `make_config`, so the value is always this
    # class default and a card's override never arrives. Teaching that path to load the card
    # would change what it measures, not where a default is declared, so it is left alone.
    #
    # KEEP IT THE SAME FOR EVERY MODEL unless a model's own prompt is genuinely wrong for
    # it. `prompt_tokens` and `ttft_ms` are reported per model and read side by side in a
    # report table, so a per-model prompt makes those columns mean a different thing in
    # each row -- the same reason the context sweep pins its eval token count across sizes.
    # An override is for a checkpoint the shared prompt does not fit, not for taste.
    #
    # NOTE it is passed RAW: the benchmark path does not chat-template it (only `--eval`
    # has `--apply-chat-template`), so an instruct checkpoint is measured on a completion
    # prompt. Overriding this with pre-formatted chat markup would hardcode a template
    # that then rots against the checkpoint's own; templating is the missing feature.
    prompt: str = "The capital of France is"
    # Extra end-of-sequence ids to stop on, beyond tokenizer.eos_token_id (which is a
    # single id). Qwen3 ends turns with either <|im_end|> or <|endoftext|>, so the
    # caller populates this from the model's generation_config.eos_token_id.
    stop_token_ids: tuple[int, ...] = ()
    smooth_alpha: float = 0.8
    qk_alpha: float = 0.5
    #: The text-decoder down_proj input clip (quant.search_input_clip): None takes the
    #: architecture's declared default (CLIP_DOWN_PROJ_ON_BY_DEFAULT), False turns it off and
    #: True forces it on for every family. Keys the cached bundle.
    clip_down_proj: bool | None = None
    #: Softmax weights as two int8 planes, P * 127 = hi + lo / 127, each multiplied by V in its
    #: own accumulation, normalised by the unquantized sum (modules.enable_two_plane_softmax,
    #: the ALTO SDPA two_plane_weights mode). Only the Metis multicore qwen3 kernel runs it.
    #: None takes the checkpoint's default (TWO_PLANE_PER_TOKEN_ON_BY_DEFAULT; read it with
    #: two_plane_softmax_enabled). Keys the cached bundle and the artifact.
    two_plane_softmax: bool | None = None
    #: Quantize the text decoder's down_proj input per token (its own absmax / 127 per row)
    #: instead of with the static per-tensor scale (quant.enable_per_token_input). Only the
    #: Metis multicore qwen3 kernel runs it. None takes the checkpoint's default (read it with
    #: per_token_down_proj_enabled). Keys the cached bundle and the artifact.
    per_token_down_proj: bool | None = None
    calibration_texts: list[str] = field(default_factory=list)
    calib_window: int = 1024  # max tokens per calibration sample
    #: Calibration windows to run per forward. The samples are independent, so stacking them
    #: is the SAME arithmetic -- observers see the same values and their min/max is unchanged
    #: -- but it amortises Python and thread dispatch, which dominate on CPU: a model whose
    #: linear attention is a per-token loop spends most of calibration in dispatch, not FLOPs
    #: (measured 3.07x for a 9B at batch 8). Costs activation memory linearly, so raise it
    #: only as far as host RAM allows.
    calib_batch: int = 1
    #: Dtype the torch reference is calibrated in. float32 is the safe default; bfloat16
    #: halves its weights (36 GB -> 18 GB for a 9B) and the memory traffic that dominates a
    #: CPU calibration. The gated-delta scan stays fp32 either way -- it accumulates over the
    #: whole sequence, so a narrower type drifts -- but the observed activation RANGES are
    #: then bf16-rounded, which perturbs the quantization scales slightly. Gate it on the
    #: perplexity check rather than assuming it is free.
    calib_dtype: str = "float32"
    num_calib_samples: int = 16  # windows, only for the calibration_texts override path
    # Diverse, chat-aware calibration mirroring the production quantizer: raw WikiText
    # for general LM coverage plus chat-templated task data (math/code/instructions/
    # knowledge) so the activation scales cover the assistant-turn / eos regime.
    # Raw-only calibration mis-quantises the eos logit (the model never stops).
    # (source, weight) pairs, the default weights are the production counts.
    # alpaca (tatsu-lab/alpaca, CC BY-NC 4.0) stays a source a user may name but is not in
    # the default: a build downloads its rows on the user's machine, and NC forbids
    # commercial use.
    calib_sources: tuple[tuple[str, int], ...] = (
        ("wikitext", 1024),
        ("gsm8k", 1024),
        ("humaneval", 164),
        ("mmlu", 1024),
    )
    # Total calibration samples (forwards) to spread across calib_sources in
    # proportion to their weights; each source is capped at its dataset size. None
    # uses the weights directly as per-source counts (the full production mix, ~3.2k).
    calib_budget: int | None = None

    def __post_init__(self) -> None:
        if not self.cal_device:
            self.cal_device = default_cal_device()
        if int(self.cal_threads) < 1:
            raise ValueError(f"cal_threads must be at least 1, got {self.cal_threads!r}")
        self._check_generation_overrides()
        # Derived, never widened: a config that names one size declares that size. Widening
        # an EXPLICIT set to admit an unmeasured `context_len` is what validate_run_size
        # refuses, and this does not do it -- it only fills a set nobody stated.
        if self.supported_context_lens is None:
            self.supported_context_lens = (self.context_len,)
        self.supported_context_lens = tuple(int(n) for n in self.supported_context_lens)
        if self.chunk_lens is not None:
            self.chunk_lens = tuple(int(n) for n in self.chunk_lens)
            self._check_chunk_lens()
            # Resolved HERE, so every reader of `config.chunk_len` -- the compile, the host
            # prefill loop, the report row, the regression manifest -- keeps reading one field
            # and none of them has to know the list exists. `dataclasses.replace` is the reason
            # this cannot be left to a property: it copies the resolved `chunk_len` forward, so
            # a `replace(config, context_len=128)` would otherwise carry 4096's chunk to 128.
            # Re-deriving it from the list here overwrites exactly that stale copy.
            self.chunk_len = self.chunk_len_for(self.context_len)
        if self.split_batch and self.prefill_batch_size != 1:
            raise ValueError(
                f"a split build (prefill_batch_size {self.prefill_batch_size} != "
                f"decode_batch_size {self.decode_batch_size}) must prefill one row at a time; "
                f"set prefill_batch_size=1, or make it equal to decode_batch_size"
            )

        if self.context_buckets is not None and len(self.context_buckets) > 1:
            self.context_buckets = tuple(int(n) for n in self.context_buckets)
            self._check_context_buckets()
        else:
            self.context_buckets = None
        self._check_prefill_widths()

    def _check_prefill_widths(self) -> None:
        """Refuse a width no build can compile as a rung: a rung's query rows are whole PWORDs.

        A width at or above the prefill graph is not refused: it compiles nothing at that size,
        so one card tuple serves every context the card declares.
        """
        odd = [w for w in self.prefill_widths if int(w) <= 0 or int(w) % 64]
        if odd:
            raise ValueError(
                f"prefill_widths {odd}: a width rung must be a positive multiple of 64 query "
                f"rows (whole PWORDs)"
            )

    def _check_generation_overrides(self) -> None:
        """Refuse an override `--generation` could never apply, or one it would apply wrongly.

        `--generation` looks a key up by its upper-case name, so a `"Europa"` key never matches
        and the build silently keeps the other part's kernel. `generation` is what selects the
        override, so an override cannot set it. `device_lm_head` is resolved at build time from the
        typed flag and the implementation, so an override of it would be dropped.
        """
        unsettable = {"generation", "generation_overrides", "device_lm_head"}
        settable = {f.name for f in fields(self)} - unsettable
        for name, values in self.generation_overrides.items():
            if name not in CORES_PER_GENERATION:
                raise ValueError(
                    f"generation_overrides key {name!r} is not a hardware generation; "
                    f"use one of {', '.join(CORES_PER_GENERATION)}"
                )
            if not isinstance(values, dict):
                raise ValueError(
                    f"generation_overrides[{name!r}] must map field names to values, not "
                    f"{type(values).__name__}"
                )
            unknown = sorted(set(values) - settable)
            if unknown:
                raise ValueError(
                    f"generation_overrides[{name!r}] sets {unknown}, which are not "
                    f"GenerationConfig fields an override may set"
                )
            if "chunk_len" in values and "chunk_lens" not in values and self.chunk_lens:
                # `__post_init__` re-derives chunk_len from the table, which would drop it
                raise ValueError(
                    f"generation_overrides[{name!r}] sets chunk_len under a chunk_lens table, "
                    f"which re-derives it; set chunk_lens in the override instead"
                )

    def _check_context_buckets(self) -> None:
        """Refuse a `context_buckets` ladder codegen or the runtime could not honour.

        Each failure is silent otherwise. Rejected:

        - a bucket that is not a positive multiple of 64: it mismatches the SDPA mask's
          block width (`context_len // 64`);
        - a ladder that is not strictly increasing, e.g. a repeat or an out-of-order entry;
        - a ladder that does not top out at `context_len`: it leaves no bucket that is the
          full context (the widest bucket keeps the bare `prefill`/`decode` names, so it
          must BE `context_len`);
        - a prefill bucket that is not a whole number of its prefill chunk
          (`chunk_len_for_bucket`): it would prefill past the K/V span its graph attends to,
          since the padded tail of the last chunk must stay inside the bucket it lands in.
          Skipped when prefill is not bucketed (`bucket_prefill=False`): prefill then compiles
          at the full context only, exactly as an unbucketed build does, which this does not
          check either.
        """
        buckets = self.resolved_context_buckets
        if any(c <= 0 or c % 64 for c in buckets):
            raise ValueError(
                f"context_buckets {buckets} must all be positive multiples of "
                f"64: the SDPA mask is one bit per 64 positions"
            )
        if list(buckets) != sorted(set(buckets)):
            raise ValueError(f"context_buckets {buckets} must be strictly increasing")
        if buckets[-1] != self.context_len:
            raise ValueError(
                f"context_buckets {buckets} must end at context_len "
                f"{self.context_len}: the widest bucket IS the full context"
            )
        # Each bucket against ITS chunk, not the one resolved for `context_len`: a narrower
        # bucket prefills at the ladder's width for its size, or at the stated chunk clamped
        # to it (see chunk_len_for_bucket), and the clamp trivially divides.
        not_divisible = {
            c: chunk
            for c in (buckets if self.bucket_prefill else ())
            if (chunk := self.chunk_len_for_bucket(c)) is not None and c % chunk
        }
        if not_divisible:
            raise ValueError(
                f"context_buckets {sorted(not_divisible)} are not multiples of their chunk_len "
                f"({not_divisible}): a chunk's padded tail must stay inside the bucket it "
                f"prefills into"
            )

    @property
    def resolved_context_buckets(self) -> tuple[int, ...]:
        """`context_buckets`, defaulted to the single full-context bucket when unset."""
        return self.context_buckets if self.context_buckets is not None else (self.context_len,)

    def context_buckets_for(self, context_len: int) -> tuple[int, ...] | None:
        """This config's ladder moved to `context_len`: the stated rungs below it, then
        `context_len` itself; None when no rung is left below it.

        Used when changing `context_len` and rederiving the context buckets with the new maximum context length.
        """
        rungs = tuple(b for b in self.context_buckets or () if b < context_len)
        return (*rungs, context_len) if rungs else None

    @property
    def prefill_context_buckets(self) -> tuple[int, ...]:
        """The spans prefill compiles at: the whole ladder, or with `bucket_prefill=False`
        only the full context_len (decode keeps the whole ladder either way)."""
        return self.resolved_context_buckets if self.bucket_prefill else (self.context_len,)

    def chunk_len_for_bucket(self, kv_span: int) -> int | None:
        """The prefill query width the `kv_span` bucket compiles at.

        Three cases (context_len=4096, bucket=256):

        - Widest bucket (`kv_span == context_len`): just `chunk_len`, unchanged, None
          included, e.g. chunk_len=1024 -> 1024 at the 4096 bucket.
        - Narrower bucket, card has a chunk-length ladder: that ladder's own width for
          this size, e.g. the ladder says 128 at 256 -> 128 at the 256 bucket.
        - Narrower bucket, no ladder: the stated chunk clamped to the bucket, or the
          bucket itself if nothing was stated, e.g. chunk_len=512 -> 256 at the 256
          bucket (512 does not fit); chunk_len=None -> 256.
        """
        if kv_span == self.context_len:
            return self.chunk_len
        try:
            chunk = self.chunk_len_for(kv_span)
        except ValueError as e:
            raise ValueError(f"context bucket {kv_span} has no prefill width: {e}") from None
        return kv_span if chunk is None else min(chunk, kv_span)

    @property
    def bucket_chunk_lens(self) -> tuple[int | None, ...]:
        """`chunk_len_for_bucket` of every prefill bucket, aligned with
        `prefill_context_buckets`."""
        return tuple(self.chunk_len_for_bucket(c) for c in self.prefill_context_buckets)

    def clamped_bucket_chunk_lens(self) -> dict[int, int]:
        """{bucket: the chunk it compiles at} for every bucket the stated chunk was clamped to.

        Empty for a build that declares a ladder (its widths already fit their sizes) and for
        an unchunked one (nothing was stated, so nothing is overridden); non-empty only when
        an explicit chunk was wider than a bucket, which the build reports once.
        """
        return {
            c: chunk
            for c, chunk in zip(self.prefill_context_buckets, self.bucket_chunk_lens)
            if c != self.context_len and chunk is not None and (self.chunk_len_for(c) or 0) > c
        }

    def _check_chunk_lens(self) -> None:
        """Refuse a `chunk_lens` that does not line up with the declared sizes.

        Both failures it catches are silent otherwise. A misaligned list hands one size's
        chunk to another, which compiles and runs and is simply the wrong prefill width; a
        chunk wider than its own context asks the prefill graph for more query positions than
        the KV cache holds, which fails deep in codegen with no mention of either number.
        """
        if len(self.chunk_lens) != len(self.supported_context_lens):
            raise ValueError(
                f"chunk_lens {self.chunk_lens} has {len(self.chunk_lens)} entries for the "
                f"{len(self.supported_context_lens)} sizes in supported_context_lens "
                f"{self.supported_context_lens}; they are positionally aligned, so a chunk "
                f"is owed for each declared size"
            )
        too_wide = [
            (context, chunk)
            for context, chunk in zip(self.supported_context_lens, self.chunk_lens)
            if chunk > context
        ]
        if too_wide:
            raise ValueError(
                f"chunk_lens entries wider than the context they prefill: {too_wide}; the "
                f"prefill graph is compiled for chunk_len query positions, which cannot "
                f"exceed the compiled context_len"
            )

    def chunk_len_for(self, context_len: int) -> int | None:
        """The chunked-prefill width this config uses at `context_len`.

        The declared pairing when `context_len` is one of the declared sizes, which is every
        build the front door admits (`validate_run_size` refuses the rest). A context sweep
        measuring a size the card has not declared yet is the one caller that asks outside the
        set, and what it gets is the widest width the card DECLARED that still fits.

        Never a width derived by clamping. A chunk is a kernel-legal value, not a number on a
        scale: qwen3.5's gated DeltaNet refuses anything that is not a multiple of its internal
        C=128, so `min(max(chunk_lens), context_len)` answering 64 for a 64-token context, or
        200 for a 200-token one, hands the compiler a width no card ever claimed to compile and
        fails inside codegen rather than by name. A context under every declared width is
        refused here instead, where the message can say so.
        """
        if self.chunk_lens is None:
            return self.chunk_len
        pairs = dict(zip(self.supported_context_lens, self.chunk_lens))
        if context_len in pairs:
            return pairs[context_len]
        fits = [chunk for chunk in self.chunk_lens if chunk <= context_len]
        if not fits:
            raise ValueError(
                f"context_len {context_len} is under every declared chunk width "
                f"{sorted(set(self.chunk_lens))}, so this model has no prefill width for it"
            )
        return max(fits)

    @property
    def split_batch(self) -> bool:
        """Does this config compile a SEPARATE prefill graph batch from the decode one?

        A split artifact's prefill and decode graphs share one decode_batch_size-row KV
        cache. Its prefill is single-row (enforced in __post_init__) and compiled once per
        cache row as `prefill_slot{row}`, each bound to its own row (see
        graph_descriptor._DescriptorBuilder). generate.py refuses to drive one; the vLLM
        plugin is the only driver that picks the row graph.
        """
        return self.prefill_batch_size != self.decode_batch_size
