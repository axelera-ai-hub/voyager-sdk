# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Ministral 3: preprocess -> vision graph -> decoder artifact -> text.

Two device artifacts, one per tower, sharing one device connection:

    image ──> processor ──> patches ──[vision graph, 1 dispatch]──> image embeds
                                                                        │
    prompt ──> tokenizer ──> input_ids ──────────────────────────> host embed
                                                                  (splice image
                                                                   embeds in)
                                                                        │
                                            [decoder artifact: prefill + decode]
                                                                        │
                                                                     tokens

The vision tower is compiled for ONE patch grid (square or not, see
Ministral3VisionConfig), so pictures are resized to it before the processor sizes them its
own way; a mismatch raises rather than silently producing the wrong token count.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path

import numpy as np
import torch

from ....shared import build_timing
from ....shared.calibration_data import (
    DEFAULT_VLM_CALIBRATION_SAMPLES,
    CalibrationSet,
    source_of,
    vlm_calibration_turns,
)
from .helpers import DEVICE_NAMES, device_name, num_ai_cores, supported_generation
from .ministral3 import Ministral3Config, patch_rows
from .text_impl import Ministral3Prompt

logger = logging.getLogger(__name__)

_USER_AGENT = "axelera-ministral3/1.0 (alto llm tests; image fetch)"

#: Mid-grey. The processor normalizes with CLIP's mean/std, so a letterbox bar lands near
#: zero, the least signal a pad can carry into the tower.
_PAD = (128, 128, 128)


# --------------------------------------------------------------------------------------
# Host preprocessing
# --------------------------------------------------------------------------------------


@dataclass
class VisionInputs:
    """One preprocessed (images, text) sample."""

    input_ids: np.ndarray  # (T,) int64
    patches: np.ndarray | None  # (num_images * num_patches, patch_dim) float32
    image_sizes: list[tuple[int, int]] = field(default_factory=list)

    @property
    def num_images(self) -> int:
        return len(self.image_sizes)


def image_cache_dir() -> Path:
    """Where downloaded images live (override with $AXELERA_IMAGE_CACHE).

    Outside the repo on purpose: demo pictures are fetched, not committed.
    """
    return Path(os.environ.get("AXELERA_IMAGE_CACHE", Path.home() / ".cache" / "axelera_images"))


def fetch_source(source) -> Path:
    """A local path for a path or an http(s)/file URL, downloading once into the cache.

    Cached by the URL's hash, written via a temporary file + rename so a killed download
    leaves nothing half-written behind.
    """
    import hashlib
    import shutil
    import urllib.parse
    import urllib.request

    text = str(source)
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme in ("", "file") and not parsed.netloc:
        return Path(urllib.parse.unquote(parsed.path) if parsed.scheme else text)
    if parsed.scheme not in ("http", "https", "file"):
        raise ValueError(f"unsupported source scheme {parsed.scheme!r}: {text}")

    cache = image_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    suffix = Path(parsed.path).suffix.lower()
    dest = cache / (hashlib.sha1(text.encode()).hexdigest()[:16] + (suffix or ".img"))
    if not dest.exists():
        logger.info("fetching %s -> %s", text, dest)
        tmp = dest.with_suffix(dest.suffix + ".part")
        # Some hosts (Wikimedia) 403 urllib's default User-Agent.
        request = urllib.request.Request(text, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out)
        tmp.rename(dest)
    return dest


def _as_rgb(image):
    """The picture as 3-channel RGB, converting only when it is not already.

    The image processor infers the channel axis from a 1 or a 3 in the shape, so RGBA would
    raise inside transformers. Alpha is dropped, not composited.
    """
    return image if image.mode == "RGB" else image.convert("RGB")


def load_image(source):
    """Open an image given a PIL image, a local path, or an http(s)/file URL (cached), as RGB.

    Every failure is a ValueError, the only kind the run CLI's REPL recovers from.
    ``load()`` forces PIL's lazy decode here, where there is still a path to name.
    """
    from PIL import Image, UnidentifiedImageError

    if isinstance(source, Image.Image):
        return _as_rgb(source)
    try:
        path = fetch_source(source)
    except OSError as error:  # HTTPError/URLError are OSError subclasses
        raise ValueError(f"could not fetch {source!r}: {error}") from error
    try:
        image = Image.open(path)
        image.load()
    except FileNotFoundError as error:
        raise ValueError(f"no such image: {path}") from error
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(
            f"{path} is not an image this model can read ({type(error).__name__}). "
            "Pictures only: Ministral 3 takes stills, not clips."
        ) from error
    return _as_rgb(image)


def fit_image(config: Ministral3Config, image):
    """Force an image onto the compiled geometry (RGB), the way the artifact was built.

    Pixtral's own resize keeps the aspect ratio, so it cannot produce one fixed grid; an
    already-fitted picture passes through the processor untouched.

    ``config.vision.fit_mode``: ``letterbox`` keeps the aspect and pads with grey,
    ``stretch`` (the default) keeps every patch and distorts.
    """
    from PIL import Image

    vision = config.vision
    height, width = vision.image_shape  # PIL sizes are (w, h); the grid is (h, w)
    if not hasattr(image, "convert"):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    image = _as_rgb(image)
    if getattr(vision, "fit_mode", "stretch") != "letterbox":
        return image.resize((width, height))
    src_width, src_height = image.size
    scale = min(width / src_width, height / src_height)
    fitted = image.resize((max(1, round(src_width * scale)), max(1, round(src_height * scale))))
    canvas = Image.new("RGB", (width, height), _PAD)
    canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
    return canvas


def check_image_sizes(config: Ministral3Config, sizes) -> list[tuple[int, int]]:
    """The processor's (height, width) per image, or a ValueError naming the fix.

    The tower is compiled for one grid; any other size would produce the wrong number of
    image tokens. Both ``render`` and a caller's own ``processor(...)`` output pass here.
    """
    vision = config.vision
    wanted = vision.image_shape
    out = []
    for size in sizes:
        pair = (int(size[0]), int(size[1]))
        if pair != wanted:
            raise ValueError(
                f"the processor produced a {pair[0]}x{pair[1]} image but the vision tower "
                f"is compiled for {wanted[0]}x{wanted[1]} (a {vision.grid_h}x{vision.grid_w} "
                "patch grid). Resize the picture(s) first (model.fit_images / "
                "pipeline.fit_image) and process them again."
            )
        out.append(pair)
    return out


def flatten_patches(config: Ministral3Config, pixel_values, image_sizes) -> np.ndarray:
    """The processor's pixel batch -> (num_images * num_patches, patch_dim) rows.

    One image's rows are the im2col of its patches in merge-block order, so the tower's
    2x2 fold is a reshape (ministral3.patch_rows); the images are then concatenated in
    prompt order, which is the order their [IMG] rows are filled in.
    """
    pixels = np.asarray(pixel_values, dtype=np.float32)
    if pixels.ndim == 3:
        pixels = pixels[None]
    if pixels.shape[0] != len(image_sizes):
        raise ValueError(f"{pixels.shape[0]} pixel batches for {len(image_sizes)} image sizes")
    return np.concatenate([patch_rows(image, config.vision) for image in pixels], axis=0)


def render(processor, config: Ministral3Config, messages: list[dict], images=None) -> VisionInputs:
    """Render a conversation (+ its pictures) into ids and flattened patch rows.

    ``messages`` is the chat-template form: ``[{"role": ..., "content": [{"type": "image"},
    {"type": "text", "text": ...}]}, ...]``.
    """
    images = [fit_image(config, image) for image in (images or [])]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    batch = processor(text=prompt, images=images or None, return_tensors="pt")
    input_ids = np.asarray(batch["input_ids"][0], dtype=np.int64)
    if not images:
        return VisionInputs(input_ids, None, [])
    sizes = check_image_sizes(config, batch["image_sizes"])
    patches = flatten_patches(config, batch["pixel_values"], sizes)
    return VisionInputs(input_ids, patches, sizes)


def build_prompt(
    config: Ministral3Config, inputs: VisionInputs, image_embeds: np.ndarray | None
) -> Ministral3Prompt:
    """Bundle the prompt's [IMG] placement for the decoder.

    Only ``[IMG]`` carries a vision row: the ``[IMG_BREAK]`` at the end of every merged row
    and the ``[IMG_END]`` that closes a picture keep their ordinary text embeddings, exactly
    as HF's placeholder mask has it.
    """
    ids = np.asarray(inputs.input_ids).reshape(-1)
    positions = np.flatnonzero(ids == config.image_token_id)
    if image_embeds is not None and len(positions) != len(image_embeds):
        raise ValueError(
            f"{len(positions)} [IMG] placeholders but {len(image_embeds)} image tokens: "
            "the compiled grid and the prompt disagree"
        )
    return Ministral3Prompt(input_ids=ids, image_positions=positions, image_embeds=image_embeds)


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------


def multimodal_calibration(
    processor,
    config: Ministral3Config,
    images=None,
    prompts=None,
    *,
    num_samples: int = DEFAULT_VLM_CALIBRATION_SAMPLES,
) -> list[dict]:
    """Calibration samples for the joint PTQ pass: real (image, question) pairs.

    Both towers are calibrated together: the decoder's activation scales have to see the
    image embeddings the vision tower actually produces.

    ``images`` may be PIL images, paths, or URLs (fetched through the image cache); omit
    them and ``num_samples`` pairs from ``shared.calibration_data.vlm_calibration_turns``
    are used, drawn from every calibration domain. ``prompts`` pairs one question with each
    picture; omit those and every picture is asked to be described.
    """
    if images is None:
        turns = vlm_calibration_turns(num_samples)
        samples = multimodal_calibration(
            processor,
            config,
            [turn.image for turn in turns],
            prompts if prompts is not None else [turn.question for turn in turns],
        )
        return CalibrationSet(samples, turns.source)
    elif prompts is None:
        # Pictures without questions: pair each with a generic prompt.
        prompts = ["Describe this image."] * len(images)
    samples = []
    for image, prompt in zip(images, prompts):
        item = render(
            processor,
            config,
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
            [load_image(image)],
        )
        samples.append(
            {
                "input_ids": torch.as_tensor(item.input_ids)[None],
                "patches": torch.as_tensor(item.patches),
            }
        )
    return samples


#: Shared with the other VLM builds.
from ...calibration import (  # noqa: E402
    calibration_device,
    require_vision_samples,
    to_device,
)


# --------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------


def load_processor(repo_id: str):
    """The checkpoint's ``PixtralProcessor``: chat template, tokenizer, image processor.

    Loads a hub repo and a built artifact alike. ``fix_mistral_regex=True`` corrects the
    Mistral tokenizers' pre-tokenizer regex, which the library otherwise warns about.
    """
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(repo_id, fix_mistral_regex=True)


def require_hf_config_support() -> None:
    """Refuse a build whose artifact could not carry its own ``config.json``.

    Checked up front rather than in ``save_hf_metadata``, which runs after both towers
    have compiled. Needs transformers 5 or newer.
    """
    from transformers import AutoConfig

    try:
        AutoConfig.for_model("ministral3")
    except Exception as exc:  # noqa: BLE001  # any refusal means the same thing
        raise RuntimeError(
            f"the installed transformers does not know the 'ministral3' config "
            f"({type(exc).__name__}), so this build could not write the artifact's "
            f"config.json and the artifact would refetch one from the hub on every load. "
            f"Build under a release that knows it: 5.0 or newer."
        ) from exc


def build_artifacts(
    repo_id: str,
    out_dir,
    *,
    calibration=None,
    calibration_source: str | None = None,
    num_samples: int = DEFAULT_VLM_CALIBRATION_SAMPLES,
    image_size: int | tuple[int, int] = 448,
    fit_mode: str = "stretch",
    context_len: int = 2048,
    chunk_len: int | None = None,
    target: str = "device",
    num_cores: int = 1,
    generation: str = "EUROPA",
    smooth_alpha: float | None = None,
    qk_alpha: float | None = None,
    device: str = "cpu",
    fp8_dequantize: bool = True,
    target_control_ir: bool = False,
    prefill_batch_size: int = 1,
    decode_batch_size: int = 1,
) -> dict:
    """Quantize once, then compile both towers into ``out_dir``.

    ``prefill_batch_size`` / ``decode_batch_size`` are the decoder's batch (the vision tower
    has none), as ``GenerationConfig`` spells them; both 1 is the batch-1 artifact.

    Returns ``{"vision": dir, "text": dir, "bundle": dir}``.

    ``calibration`` is a sample list from ``multimodal_calibration``; omitted, it is
    ``num_samples`` pairs (every calibration domain) at this repo's geometry.
    ``calibration_source`` names a caller's own set for metadata.json; the default set
    names itself (the corpora it was read from), and a caller's set with no name records none.

    ``image_size`` is the geometry the vision tower is pinned to: a square side, or an
    (height, width) pair. One artifact serves exactly ONE geometry (the patch count, the
    2-D rotary tables and the attention mask are all baked at it), so a second resolution
    is a second call.

    ``fit_mode`` ("stretch" | "letterbox") is how non-square pictures are made to fit it;
    it is recorded in the bundle, so inference reproduces the geometry calibration saw.

    ``chunk_len`` compiles the prefill graph for that many query positions instead of the
    whole ``context_len``, and the host then ingests a prompt in chunks, so prefill cost
    scales with the prompt. The decoder is attention-only, so the last partial chunk is
    padded (``chunked_remainder_via_padded_chunk``) rather than replayed token by token.
    None keeps the one full-context graph, which is what the shipped cards build.

    ``qk_alpha`` must be None: neither tower has QK-Norm (see ``ministral3.quantize_model``),
    so QK smoothing is not part of this scheme. It is accepted only to be refused.

    ``fp8_dequantize`` reads an fp8 release by dequantizing it; off, such a checkpoint is
    refused, so a build can assert it came from float weights (the ``-BF16`` mirrors).

    ``generation`` ("OMEGA" | "EUROPA") goes to both towers: they share a device, so they
    must agree. ``num_cores`` is checked against that generation's core count before the
    checkpoint load.

    ``device`` is the **torch** device the reference calibrates on ("cpu", "cuda:1", ...),
    distinct from that target. The model comes back to the host before export.
    """
    from ...generate import GenerationConfig, build_quantized_model
    from ...implementation import get_implementation
    from ...vlm_quant import calibrate_and_quantize, resolve
    from .ministral3 import (
        QUANT_RECIPE,
        Ministral3ForConditionalGeneration,
        config_from_pretrained,
    )
    from .vision_impl import build_vision_graph

    out_dir = Path(out_dir)
    generation = supported_generation(generation)
    calib_device = calibration_device(device)
    if fit_mode not in ("letterbox", "stretch"):
        raise ValueError(f"fit_mode must be 'letterbox' or 'stretch', not {fit_mode!r}")
    if qk_alpha is not None:
        raise ValueError(
            f"qk_alpha must be None for Ministral 3, not {qk_alpha!r}: neither tower has "
            "QK-Norm, so Q and K go straight from their projections into RoPE and the "
            "per-head-dim rescale is not part of the scheme (the same reasoning as Llama's). "
            "Accepting a value would record a smoothing setting the build did not use."
        )
    cores_available = num_ai_cores(generation)
    if not 1 <= num_cores <= cores_available:
        raise ValueError(
            f"num_cores={num_cores}: {device_name(generation)} ({generation}) has "
            f"{cores_available} AI cores"
        )
    if num_cores == 1 and 1 < prefill_batch_size == decode_batch_size:
        # The single-core kernel takes no chunk_len, so a uniform batch would compile a
        # full-context N-row prefill (the shape the batched chunk cap exists to avoid) while
        # the host loop feeds it chunks. Any other prefill batch is the config's to refuse.
        raise ValueError(
            f"prefill_batch_size={prefill_batch_size} needs num_cores > 1 for Ministral 3: "
            "its single-core decoder kernel cannot chunk a batched prefill. Build on more "
            "cores, or split the batch (--prefill-batch-size 1)."
        )
    # The multicore kernel shards SDPA heads and the MLP matmuls; one core uses the
    # single-core kernel.
    implementation = "ministral3-metis-multicore" if num_cores > 1 else "ministral3-metis-opt"
    # Before the checkpoint load: the config refuses a batch pair the decoder cannot compile,
    # and the calibration after this is most of a build.
    text_config = GenerationConfig(
        implementation=implementation,
        repo_id=repo_id,
        artifact_dir=out_dir / "text",
        context_len=context_len,
        chunk_len=chunk_len,
        num_cores=num_cores,
        generation=generation,
        target=target,
        device="cpu",  # the reference is back on the host by the time it compiles
        target_control_ir=target_control_ir,
        prefill_batch_size=prefill_batch_size,
        decode_batch_size=decode_batch_size,
    )
    # After the argument checks, still before the checkpoint load.
    require_hf_config_support()
    if num_cores > 1:  # the multicore kernel cannot carry the Q temperature past its period
        from .text_impl import Ministral3MulticoreImplementation

        text = config_from_pretrained(repo_id, image_size=image_size).text
        Ministral3MulticoreImplementation._check_temperature_is_identity(
            text.attn_temperature_beta, text.rope_original_max_position_embeddings, context_len
        )

    # quantize_attention=True: the decoder layer kernel binds calibrated SDPA scales.
    model = Ministral3ForConditionalGeneration.from_pretrained(
        repo_id,
        image_size=image_size,
        device=calib_device,
        quantize_attention=True,
        fp8_dequantize=fp8_dequantize,
    )
    # Set before calibration and carried in the bundle, so inference reproduces it.
    model.config.vision.fit_mode = fit_mode
    if calibration is None:
        calibration = multimodal_calibration(
            load_processor(repo_id), model.config, num_samples=num_samples
        )
    calibration_source = source_of(calibration, calibration_source)
    require_vision_samples(calibration, "patches", "ministral3.pipeline.multimodal_calibration")
    calibration = [to_device(sample, calib_device) for sample in calibration]
    logger.info(
        "calibrating %s on %d multimodal samples (%s)", repo_id, len(calibration), calib_device
    )
    # The family's quantization is declared in `ministral3.QUANT_RECIPE`; the step is shared.
    calibrate_and_quantize(
        model,
        calibration,
        resolve(QUANT_RECIPE, smooth_alpha=smooth_alpha, qk_alpha=qk_alpha),
    )
    model.to("cpu")

    bundle = build_quantized_model("ministral3", model)
    bundle.save(out_dir / "quantized_model")
    with build_timing.compiling():
        text_dir = get_implementation(implementation).compile(bundle, text_config)

        from axelera.compiler.alto.compiler.config import Target

        vision_dir, _ = build_vision_graph(
            model,
            out_dir / "vision",
            target=Target.DEVICE if target == "device" else Target.AICORE_SIM,
            cores=num_cores,
            generation=generation,
            target_control_ir=target_control_ir,
        )
    # Last, so a half-built directory is not mistaken for a loadable one.
    save_hf_metadata(out_dir, repo_id, model.config.vision.image_shape)
    built = {
        "vision": Path(vision_dir),
        "text": Path(text_dir),
        "bundle": out_dir / "quantized_model",
    }
    if calibration_source is not None:
        built["calibration_source"] = calibration_source
    return built


# --------------------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------------------


def _weight_gb(directory: Path) -> float:
    """What a built tower weighs on disk: what the runtime actually tried to upload."""
    return sum(f.stat().st_size for f in Path(directory).rglob("*") if f.is_file()) / 1e9


def artifacts(artifact_dir) -> dict:
    """The three directories build_artifacts writes, as the loaders want them."""
    artifact_dir = Path(artifact_dir)
    return {
        "vision": artifact_dir / "vision",
        "text": artifact_dir / "text",
        "bundle": artifact_dir / "quantized_model",
    }


def hf_metadata_dir(artifact_dir) -> Path | None:
    """The artifact directory itself if ``save_hf_metadata`` wrote HF files into it.

    None when there is no config.json; callers then fall back to the recorded repo id.
    """
    path = Path(artifact_dir)
    return path if (path / "config.json").exists() else None


def save_hf_metadata(out_dir, repo_id: str, image_shape: tuple[int, int]) -> None:
    """Write the HuggingFace-side files into a built artifact.

    Makes the artifact directory loadable through the stock Auto classes with no network.
    The saved image processor is pinned to the compiled geometry's longest edge; a
    differently shaped picture still needs ``fit_images`` first.
    """
    from transformers import GenerationConfig as HFGenerationConfig

    from .hf_model import artifact_config

    out_dir = Path(out_dir)
    height, width = image_shape
    processor = load_processor(repo_id)
    processor.image_processor.size = {"longest_edge": max(height, width)}
    processor.save_pretrained(out_dir)
    # The checkpoint's sampling defaults travel with the artifact.
    HFGenerationConfig.from_pretrained(repo_id).save_pretrained(out_dir)
    artifact_config(repo_id).save_pretrained(out_dir)


def add_artifact_args(parser, *, log_level: str = "WARNING"):
    """The flags every tool here needs to open a built artifact (the run CLI, benchmark)."""
    parser.add_argument("--artifact-dir", required=True, type=Path)
    parser.add_argument(
        "--repo-id", default=None, help="processor/tokenizer repo (default: the artifact's)"
    )
    parser.add_argument(
        "--generation",
        default=None,
        choices=tuple(DEVICE_NAMES),
        help="hardware generation the artifact was compiled for (default: the artifact's "
        "own record; only needed for a tower built before that was written)",
    )
    parser.add_argument(
        "--log-level", default=log_level, choices=("DEBUG", "INFO", "WARNING", "ERROR")
    )
    return parser


def open_artifact(artifact_dir, repo_id: str | None = None) -> tuple[dict, str]:
    """(tower directories, repo id) for a built artifact, the repo id off it if unset."""
    from ...generate import artifact_repo_id

    dirs = artifacts(artifact_dir)
    repo_id = repo_id or artifact_repo_id(dirs["text"])
    if repo_id is None:
        raise ValueError(
            f"no repo id recorded in {artifact_dir}; pass --repo-id (repo_id=) explicitly"
        )
    return dirs, repo_id


def artifact_generation(vision_dir) -> str | None:
    """The generation a compiled vision tower recorded, or None if it recorded none.

    ``build_vision_graph`` writes it into meta.json.
    """
    import json

    meta = Path(vision_dir) / "meta.json"
    if not meta.exists():
        return None
    return json.loads(meta.read_text()).get("generation")


class Ministral3Pipeline:
    """A loaded Ministral 3: both compiled towers plus the host glue between them."""

    def __init__(
        self, artifacts: dict, repo_id: str, *, generation: str | None = None, device=None
    ):
        import json

        from ...generate import RuntimeModel
        from ...implementation import get_implementation
        from .vision_impl import Ministral3VisionDevice

        text_dir = Path(artifacts["text"])
        self.repo_id = repo_id
        # The artifact's own processor (chat template and compiled geometry); the repo id
        # when the artifact carries none.
        self.processor = load_processor(str(hf_metadata_dir(text_dir.parent) or repo_id))
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.pipeline = json.loads((text_dir / "pipeline.json").read_text())
        self.host_params = dict(np.load(text_dir / self.pipeline["host_params"]))
        self.impl = get_implementation(self.pipeline["implementation"])
        self.impl._adopt_rope_params(self.host_params)  # this artifact's tables, not the last's
        # The artifact's own record wins; `generation` covers towers that recorded none,
        # and a mismatch is refused.
        recorded = artifact_generation(artifacts["vision"])
        if recorded and generation and supported_generation(generation) != recorded.upper():
            raise ValueError(
                f"this artifact was compiled for {recorded.upper()} but "
                f"generation={str(generation).upper()} was asked for; drop the flag to use "
                "the artifact's own"
            )
        self.generation = supported_generation(recorded or generation or "EUROPA")
        # Claim the WHOLE card, not just the cores the decoder was compiled for: the decoder's
        # pools are sized against the full L2 (`resources` = 1.0), and a connection gets only
        # its claimed share of it. The two towers are the card's only tenants.
        self.text_runtime = RuntimeModel(
            text_dir / "model.json", num_sub_devices=num_ai_cores(self.generation), device=device
        )
        # Both towers share one device connection: a second Context would claim the
        # sub-devices again and fail.
        try:
            self.vision = Ministral3VisionDevice.load(
                artifacts["vision"], share_from=self.text_runtime, generation=self.generation
            )
        except Exception as refusal:
            # Almost always out of device memory. Release the card before raising so the
            # next run is not blocked.
            self.text_runtime.release()
            raise RuntimeError(
                f"the decoder ({_weight_gb(text_dir):.2f} GB) and the vision tower "
                f"({_weight_gb(artifacts['vision']):.2f} GB) do not fit this device "
                "together. They must be resident at once; run this model on a device with "
                "more memory (`axdevice` prints what this one has)."
            ) from refusal
        # The model config travels with the quantized bundle (written next to the towers).
        bundle_dir = Path(artifacts.get("bundle", text_dir.parent / "quantized_model"))
        manifest = json.loads((bundle_dir / "quantized_model.json").read_text())
        self.config = Ministral3Config(**manifest["config"])

    @property
    def context_len(self) -> int:
        return int(self.pipeline["context_len"])

    @property
    def chunk_len(self) -> int | None:
        """Width of the chunked prefill graph, or None if the build has only a full one.

        Read off the artifact.
        """
        return self.pipeline.get("chunk_len") or None

    @property
    def num_cores(self) -> int:
        """AI cores this artifact places work on, read off it, never asked for."""
        return int(self.text_runtime.cores)

    def default_config(self, **overrides):
        from ...generate import GenerationConfig

        # chunk_len tells the decode loop to ingest the prompt in chunks.
        settings = {"context_len": self.context_len, "chunk_len": self.chunk_len}
        settings.update(overrides)
        return GenerationConfig(**settings)

    # --- the two towers, drivable separately ---------------------------------------

    def encode_images(self, images) -> np.ndarray:
        """Picture(s) -> merged image embeddings: the vision tower alone.

        Rows come back in image order, the order the decoder's [IMG] rows are filled in.
        """
        images = list(images)
        inputs = render(
            self.processor,
            self.config,
            [{"role": "user", "content": [{"type": "image"} for _ in images]}],
            images,
        )
        return self.vision.encode(inputs.patches)

    def prepare(self, messages: list[dict], images=None, vision=None) -> Ministral3Prompt:
        """Render a conversation and encode its pictures; returns the decoder prompt.

        ``vision`` reuses an earlier ``encode_images`` result, so a chat turn does not
        re-encode the same picture.
        """
        return self.prepare_inputs(render(self.processor, self.config, messages, images), vision)

    def prepare_inputs(self, inputs: VisionInputs, vision=None) -> Ministral3Prompt:
        """Preprocessed inputs -> decoder prompt: encode the vision side, place the rows.

        For callers that ran the HF processor themselves (the HF-API shim).
        """
        if vision is None and inputs.patches is not None:
            vision = self.vision.encode(inputs.patches)
        return build_prompt(self.config, inputs, vision)

    def _drive(self, generate, prompt: Ministral3Prompt, config):
        """Run one of the implementation's generators with the prompt context set.

        This drives ONE request (``set_prompt``): it goes in as a batch of one and lane 0 is
        unwrapped back out (a batch of requests goes through ``vlm_batch.drive_rows`` and
        ``set_row_prompts`` instead). A finished lane reports None.
        """
        self.impl.set_prompt(prompt)
        try:
            for step in generate(
                self.text_runtime,
                self.tokenizer,
                [[int(t) for t in prompt.input_ids]],
                config or self.default_config(),
                host_params=self.host_params,
            ):
                if step[0] is None:
                    break
                yield step[0]
        finally:
            self.impl.set_prompt(None)

    def stream(self, prompt: Ministral3Prompt, config=None):
        """Drive the decoder over a prepared prompt, yielding cumulative text."""
        yield from self._drive(self.impl.generate_batch, prompt, config)

    def stream_token_ids(self, prompt: Ministral3Prompt, config=None):
        """The token-id form of ``stream`` (what the benchmark times)."""
        yield from self._drive(self.impl.generate_batch_token_ids, prompt, config)
