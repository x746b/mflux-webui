"""Commands and options added with mflux 0.24: FIBO 2, Anima, MOSS-Image, Iris and the lighter encoders/decoders."""

import importlib
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from mflux.web.x746b_ui.adapters import ADAPTERS, ModelCacheKey
from mflux.web.x746b_ui.invocation import InvocationError
from tests.web.test_app import make_app
from tests.web.test_mflux_023_commands import invocation, upload, validated

pytestmark = pytest.mark.fast

FIBO2 = "mflux-generate-fibo2"
FIBO2_EDIT = "mflux-generate-fibo2-edit"
ANIMA = "mflux-generate-anima"
MOSS = "mflux-generate-moss-image"
IRIS = "mflux-generate-iris"
FLUX2 = "mflux-generate-flux2"
QWEN21 = "mflux-generate-qwen-2.1"
QWEN21_EDIT = "mflux-generate-qwen-2.1-edit"


@pytest.fixture
def web(tmp_path):
    return make_app(tmp_path)


@pytest.fixture(scope="module")
def schema():
    from mflux.web.x746b_ui.schema import FormSchema

    return FormSchema()


# ---------- Schemas ----------


@pytest.mark.parametrize(
    "command,models",
    [
        (FIBO2, {"fibo2": 50, "fibo2-edit-turbo": 4}),
        (FIBO2_EDIT, {"fibo2": 50, "fibo2-edit-turbo": 4}),
        (ANIMA, {"anima-turbo": 10, "anima-aesthetic": 30, "anima-base": 30}),
        (MOSS, {"moss-image-sft": 50, "moss-image-base": 50}),
        (IRIS, {"iris-3b": 4, "iris-3b-base": 100}),
    ],
)
def test_new_commands_offer_their_models_with_step_defaults(schema, command, models):
    spec = schema.command(command)
    assert spec["available"], spec.get("error")
    assert {m["name"]: m["default_steps"] for m in spec["models"]} == models


def test_new_command_forms_follow_the_parsers(schema):
    fibo2 = schema.fields_by_flag(FIBO2)
    assert {"--text-images", "--cfg-end", "--step-cache-ratio", "--vae-full-precision", "--lora"} <= fibo2.keys()
    assert not {"--expand-prompt", "--scheduler", "--lora-style"} & fibo2.keys()
    assert fibo2["--text-images"]["negative_flag"] == "--no-text-images"
    assert fibo2["--cfg-end"]["label"] == "CFG end (fraction of steps)"
    # The edit command keeps the option list of the generate command.
    assert "--expand-prompt" not in schema.fields_by_flag(FIBO2_EDIT)
    anima = schema.fields_by_flag(ANIMA)
    assert anima["--scheduler"]["choices"] == ["er_sde", "euler"]
    assert anima["--scheduler"]["default"] == "er_sde"
    moss = schema.fields_by_flag(MOSS)
    assert moss["--bake-lora"]["default"] is False
    assert not {"--scheduler", "--uncond-skip-layers"} & moss.keys()
    iris = schema.fields_by_flag(IRIS)
    assert not {"--lora", "--scheduler", "--vae-tiling", "--compute-precision"} & iris.keys()


def test_fibo2_edit_takes_five_references_and_a_mask_slot(schema):
    from mflux.models.fibo2.variants.edit.fibo2_edit_images import Fibo2EditImages

    spec = schema.command(FIBO2_EDIT)
    assert spec["max_references"] == Fibo2EditImages.MAX_IMAGES == 5
    assert [i["flag"] for i in spec["image_inputs"]] == ["--mask-path"]
    assert "--mask-path" not in schema.fields_by_flag(FIBO2_EDIT)


def test_new_flags_of_existing_commands_are_offered(schema):
    flux2 = schema.fields_by_flag(FLUX2)
    assert {"--small-text-encoder", "--small-decoder", "--vae-full-precision"} <= flux2.keys()
    assert flux2["--small-text-encoder"]["group"] == "model"
    assert flux2["--small-decoder"]["group"] == "memory"
    for command in (QWEN21, QWEN21_EDIT):
        assert "--small-text-encoder" in schema.fields_by_flag(command)
    for command in ("mflux-generate-flux3", "mflux-generate-z-image-turbo", "mflux-generate-ernie-image"):
        assert schema.fields_by_flag(command)["--vae-full-precision"]["group"] == "memory"


# ---------- FIBO 2 ----------


def test_fibo2_checks_a_json_caption_before_loading(web):
    caption = json.dumps({"short_description": 3})
    with pytest.raises(InvocationError, match="JSON caption"):
        invocation(web, FIBO2, {"--prompt": caption}).validate()
    assert invocation(web, FIBO2, {"--prompt": "a red teapot on a wooden table"}).validate() == []


def test_fibo2_reports_options_unused_without_guidance(web):
    messages = invocation(web, FIBO2, {"--negative-prompt": "blur", "--cfg-end": 0.5}, "fibo2-edit-turbo").validate()
    assert any(m.startswith("--negative-prompt is ignored") for m in messages)
    assert any(m.startswith("--cfg-end is ignored") for m in messages)
    assert invocation(web, FIBO2, {"--negative-prompt": "blur", "--cfg-end": 0.5}).validate() == []
    messages = invocation(web, FIBO2, {"--guidance": 4.0}, "fibo2-edit-turbo").validate()
    assert any("distilled to run without guidance" in m for m in messages)


@pytest.mark.parametrize("value,ok", [(0, False), (0.4, True), (1, True), (1.5, False)])
def test_cfg_end_is_a_fraction_of_steps(web, value, ok):
    if ok:
        assert validated(web, FIBO2, {"--cfg-end": value}).cfg_end == value
    else:
        with pytest.raises(InvocationError, match="--cfg-end"):
            invocation(web, FIBO2, {"--cfg-end": value})


def test_fibo2_edit_forwards_references_and_mask(web):
    image, mask = upload(web, (64, 48)), upload(web, (64, 48))
    args = validated(web, FIBO2_EDIT, references=[image], image_inputs={"--mask-path": mask})
    assert [Path(p).name for p in args.image_paths] == [image]
    assert Path(args.mask_path) == web.settings.upload_dir / mask
    seen = []
    ADAPTERS[FIBO2_EDIT].generate(SimpleNamespace(generate_image=lambda **kw: seen.append(kw)), args, 5, "a hat")
    assert seen[0]["mask_path"] == args.mask_path
    assert (seen[0]["width"], seen[0]["height"]) == (None, None)


def test_fibo2_edit_mask_needs_a_single_image(web):
    images = [upload(web), upload(web)]
    with pytest.raises(InvocationError, match="single image"):
        invocation(web, FIBO2_EDIT, references=images, image_inputs={"--mask-path": upload(web)}).validate()
    with pytest.raises(InvocationError, match="up to 5"):
        invocation(web, FIBO2_EDIT, references=[upload(web)] * 6)


def test_fibo2_text_images_can_be_turned_off(web):
    args = validated(web, FIBO2, {"--text-images": False})
    assert args.render_text_images is False
    assert "--no-text-images" in invocation(web, FIBO2, {"--text-images": False}).shell_command()


def test_fibo2_rejects_expand_prompt(web):
    with pytest.raises(InvocationError, match="Option not allowed: --expand-prompt"):
        invocation(web, FIBO2, {"--expand-prompt": True})


# ---------- Anima, MOSS-Image, Iris ----------


def test_anima_reports_negative_prompt_only_at_guidance_one(web):
    messages = invocation(web, ANIMA, {"--negative-prompt": "blur"}).validate()
    assert any("Negative prompt is ignored" in m for m in messages)
    assert invocation(web, ANIMA, {"--negative-prompt": "blur"}, "anima-aesthetic").validate() == []
    assert invocation(web, ANIMA, {"--negative-prompt": "blur", "--guidance": 3.0}).validate() == []


def test_anima_sampler_reaches_generation(web):
    args = validated(web, ANIMA, {"--scheduler": "euler"}, "anima-base")
    seen = []
    ADAPTERS[ANIMA].generate(SimpleNamespace(generate_image=lambda **kw: seen.append(kw)), args, 1, "a fox")
    assert seen[0]["scheduler"] == "euler"
    with pytest.raises(InvocationError, match="must be one of er_sde, euler"):
        invocation(web, ANIMA, {"--scheduler": "linear"})


def test_moss_image_forwards_guidance_and_step_cache(web):
    args = validated(web, MOSS, {"--step-cache-ratio": 0.25}, "moss-image-base")
    seen = []
    ADAPTERS[MOSS].generate(SimpleNamespace(generate_image=lambda **kw: seen.append(kw)), args, 1, "a fox")
    assert seen[0]["guidance"] == 3.0
    assert seen[0]["step_cache_ratio"] == 0.25


def test_iris_checks_its_patch_size(web):
    with pytest.raises(InvocationError, match="multiples of 16"):
        invocation(web, IRIS, {"--width": "1000"}).validate()
    assert invocation(web, IRIS, {"--width": "512", "--height": "768"}).validate() == []


def test_iris_turbo_reports_base_only_options(web):
    messages = invocation(web, IRIS, {"--guidance": 3.0, "--steps": 20}).validate()
    assert any(m.startswith("--guidance is ignored") for m in messages)
    assert any(m.startswith("--steps is ignored") for m in messages)
    assert invocation(web, IRIS, {"--guidance": 3.0, "--steps": 20}, "iris-3b-base").validate() == []


def test_iris_loads_and_generates_at_the_default_size(web, monkeypatch):
    seen = []
    monkeypatch.setattr(importlib.import_module("mflux.models.iris.variants"), "Iris", lambda **kw: seen.append(kw))
    args = validated(web, IRIS, {"--quantize": "8"}, "iris-3b-base")
    ADAPTERS[IRIS].load(args)
    assert seen[0]["model_config"].aliases[0] == "iris-3b-base"
    assert seen[0]["model_config"].supports_guidance
    assert seen[0]["quantize"] == 8
    ADAPTERS[IRIS].generate(SimpleNamespace(generate_image=lambda **kw: seen.append(kw)), args, 2, "a fox")
    assert (seen[1]["width"], seen[1]["height"]) == (1024, 1024)


def test_preview_of_a_model_without_vae_uses_the_pixels(monkeypatch):
    import mlx.core as mx
    from mflux.utils.image_util import ImageUtil

    from mflux.web.x746b_ui.runner import WebProgressCallback

    seen = []

    def to_image(decoded_latents, **kwargs):
        seen.append(decoded_latents)
        return SimpleNamespace(image=Image.new("RGB", (32, 32)))

    monkeypatch.setattr(ImageUtil, "to_image", staticmethod(to_image))

    class PixelModel:
        bits = None

    model = PixelModel()
    creator = SimpleNamespace(unpack_latents=lambda latents, height, width: latents)
    callback = WebProgressCallback(SimpleNamespace(), model, creator)
    pixels = mx.zeros((1, 3, 32, 32))
    assert callback._preview(pixels, SimpleNamespace(height=32, width=32), 1, "p").startswith(b"\xff\xd8")
    assert seen[0] is pixels


# ---------- Smaller encoders, decoders and the VAE decode mode ----------


def test_flux2_small_decoder_excludes_pid(web):
    with pytest.raises(InvocationError, match="PiD"):
        invocation(web, FLUX2, {"--small-decoder": True, "--pid-decode": True}).validate()


def test_flux2_small_text_encoder_needs_a_4b_model(web):
    with pytest.raises(InvocationError, match="klein-4B"):
        invocation(web, FLUX2, {"--small-text-encoder": True}, "flux2-klein-9b").validate()
    invocation(web, FLUX2, {"--small-text-encoder": True}, "flux2-klein-base-4b").validate()


def test_flux2_load_forwards_small_parts_and_full_precision_decode(web, monkeypatch):
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder

    seen = []

    def fake(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(vae=SimpleNamespace(decode_mode=VAEBlockDecoder.LOW_MEMORY))

    monkeypatch.setattr(importlib.import_module("mflux.models.flux2.variants"), "Flux2Klein", fake)
    options = {"--small-text-encoder": True, "--small-decoder": True, "--vae-full-precision": True}
    model = ADAPTERS[FLUX2].load(validated(web, FLUX2, options))
    assert seen[0]["small_text_encoder"] is True and seen[0]["small_decoder"] is True
    assert model.vae.decode_mode == VAEBlockDecoder.FULL_PRECISION
    model = ADAPTERS[FLUX2].load(validated(web, FLUX2))
    assert seen[1]["small_text_encoder"] is False and seen[1]["small_decoder"] is False
    assert model.vae.decode_mode == VAEBlockDecoder.LOW_MEMORY


@pytest.mark.parametrize("command", ["mflux-generate-flux3", "mflux-generate-flux3-edit"])
def test_flux3_applies_full_precision_decode(web, monkeypatch, command):
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder

    class_name = "Flux3KleinEdit" if command.endswith("edit") else "Flux3Klein"
    monkeypatch.setattr(
        importlib.import_module("mflux.models.flux3.variants"),
        class_name,
        lambda **kw: SimpleNamespace(vae=SimpleNamespace(decode_mode=VAEBlockDecoder.LOW_MEMORY)),
    )
    extra = {"references": [upload(web)]} if command.endswith("edit") else {}
    model = ADAPTERS[command].load(validated(web, command, {"--vae-full-precision": True}, **extra))
    assert model.vae.decode_mode == VAEBlockDecoder.FULL_PRECISION


def test_qwen21_small_text_encoder_reaches_constructor(web, monkeypatch):
    seen = []
    module = importlib.import_module("mflux.models.qwen21.variants.txt2img.qwen_image_21")
    monkeypatch.setattr(module, "QwenImage21", lambda **kwargs: seen.append(kwargs))
    ADAPTERS[QWEN21].load(validated(web, QWEN21, {"--small-text-encoder": True}))
    assert seen[0]["small_text_encoder"] is True


def test_qwen21_edit_small_text_encoder_excludes_vision_chat(web):
    with pytest.raises(InvocationError, match="native Qwen3-VL"):
        invocation(
            web, QWEN21_EDIT, {"--small-text-encoder": True, "--auto-mask": "the cup"}, references=[upload(web)]
        ).validate()


@pytest.mark.parametrize("flag", ["small_text_encoder", "small_decoder", "vae_full_precision"])
def test_load_time_flags_are_part_of_the_cache_key(web, flag):
    args = validated(web, FLUX2)
    changed = Namespace(**{**vars(args), flag: True})
    assert ModelCacheKey.of(FLUX2, changed) != ModelCacheKey.of(FLUX2, args)
    assert ModelCacheKey.describe(ModelCacheKey.of(FLUX2, changed))["command"] == FLUX2
    # Commands without the option keep a stable key.
    moss = validated(web, MOSS)
    assert ModelCacheKey.of(MOSS, moss) == ModelCacheKey.of(MOSS, Namespace(**vars(moss)))
