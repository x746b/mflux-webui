"""Commands and options added with mflux 0.25: SenseNova, DreamLite, Ideogram 4.6, SSD streaming, pre-quantized repos."""

import importlib
import json
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from mflux.web.x746b_ui.adapters import ADAPTERS, ModelCacheKey
from mflux.web.x746b_ui.invocation import InvocationError
from tests.web.test_app import make_app
from tests.web.test_mflux_023_commands import invocation, upload, validated
from tests.web.test_runner import FakeAdapter, FakeInvocation, wait

pytestmark = pytest.mark.fast

SENSENOVA = "mflux-generate-sensenova"
DREAMLITE = "mflux-generate-dreamlite"
DREAMLITE_EDIT = "mflux-generate-dreamlite-edit"
IDEOGRAM = "mflux-generate-ideogram4.6"
IDEOGRAM_EDIT = "mflux-generate-ideogram4.6-edit"
IRIS = "mflux-generate-iris"
MOSS = "mflux-generate-moss-image"
QWEN21 = "mflux-generate-qwen-2.1"
QWEN21_EDIT = "mflux-generate-qwen-2.1-edit"
QWEN21_CONTROLNET = "mflux-generate-qwen-2.1-controlnet"
ZIMAGE_TURBO = "mflux-generate-z-image-turbo"
STREAMING = [MOSS, QWEN21, ZIMAGE_TURBO]


@pytest.fixture
def web(tmp_path):
    return make_app(tmp_path)


@pytest.fixture(scope="module")
def schema():
    from mflux.web.x746b_ui.schema import FormSchema

    return FormSchema()


@pytest.fixture
def runner():
    from mflux.web.x746b_ui.runner import JobRunner

    runner = JobRunner(cache_size=2)
    runner.start()
    yield runner
    runner.stop()


@pytest.fixture(autouse=True)
def restored_core_state(monkeypatch):
    from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
    from mflux.utils.generated_image import GeneratedImage

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(GeneratedImage, "weights_repo", None)


def generated(command, args, **model):
    seen = []
    fake = SimpleNamespace(generate_image=lambda **kwargs: seen.append(kwargs), **model)
    ADAPTERS[command].generate(fake, args, 1, "a fox")
    return seen[0]


def with_lora(web, tmp_path, command, options=None, model=None, count=1, metadata=None):
    job = invocation(web, command, options, model)
    header = json.dumps({"__metadata__": metadata or {}}).encode()
    for index in range(count):
        path = tmp_path / f"lora{index}.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header)
        job.lora_argv += ["--lora", str(path), "1.0"]
    job.provided_flags.add("--lora")
    return job


# ---------- Schemas ----------


@pytest.mark.parametrize(
    "command,models",
    [
        (SENSENOVA, {"sensenova-u1.5": 50}),
        (DREAMLITE, {"dreamlite": 28, "dreamlite-mobile": 4}),
        (DREAMLITE_EDIT, {"dreamlite": 28, "dreamlite-mobile": 4}),
        (IDEOGRAM, {"ideogram-4.6-dev": 12}),
        (IDEOGRAM_EDIT, {"ideogram-4.6-dev": 12}),
    ],
)
def test_new_commands_offer_their_models_with_step_defaults(schema, command, models):
    spec = schema.command(command)
    assert spec["available"], spec.get("error")
    assert {m["name"]: m["default_steps"] for m in spec["models"]} == models


def test_new_command_forms_follow_the_parsers(schema):
    sensenova = schema.fields_by_flag(SENSENOVA)
    assert sensenova["--bake-lora"]["default"] is False
    assert not {"--negative-prompt", "--scheduler", "--vae-tiling"} & sensenova.keys()
    for command in (IDEOGRAM, IDEOGRAM_EDIT):
        assert not {"--negative-prompt", "--guidance", "--scheduler", "--lora"} & schema.fields_by_flag(command).keys()
    assert schema.fields_by_flag(IDEOGRAM_EDIT)["--no-snapback"]["widget"] == "checkbox"
    assert schema.fields_by_flag(DREAMLITE_EDIT)["--image-guidance"]["widget"] == "number"
    assert schema.command(DREAMLITE_EDIT)["max_references"] == 1
    assert schema.command(SENSENOVA)["dimension_step"] == schema.command(DREAMLITE)["dimension_step"] == 32


def test_new_flags_of_existing_commands_are_offered(schema):
    assert [name for name in ADAPTERS if "--ssd-stream" in schema.fields_by_flag(name)] == sorted(
        STREAMING, key=list(ADAPTERS).index
    )
    assert "--stream-lora" in schema.fields_by_flag(MOSS)
    assert "--small-text-encoder" in schema.fields_by_flag(ZIMAGE_TURBO)
    assert "--lora" in schema.fields_by_flag(IRIS)
    for command in (QWEN21, QWEN21_EDIT, QWEN21_CONTROLNET):
        assert "--vae-full-precision" in schema.fields_by_flag(command)


@pytest.mark.parametrize("command", list(ADAPTERS))
def test_quantize_offers_upstream_levels_and_words(schema, command):
    field = schema.fields_by_flag(command)["--quantize"]
    assert field["choices"] == ["3", "4", "5", "6", "8", "bf16", "none"]
    assert field["default_label"].startswith("Auto")


# ---------- New models ----------


@pytest.mark.parametrize(
    "command,options,message",
    [
        (SENSENOVA, {"--width": 1000}, "multiples of 32"),
        (DREAMLITE, {"--width": 1000}, "multiples of 32"),
        (IDEOGRAM, {"--width": 128}, "256"),
        (IDEOGRAM, {"--width": 2048, "--height": 256}, "aspect ratio"),
        (SENSENOVA, {"--width": 100000}, "between 16 and 8192"),
    ],
)
def test_sizes_are_checked_before_loading(web, command, options, message):
    with pytest.raises(InvocationError, match=message):
        invocation(web, command, options).validate()


def test_sensenova_forwards_guidance_and_steps(web):
    seen = generated(SENSENOVA, validated(web, SENSENOVA, {"--steps": 8, "--guidance": 1.0}))
    assert (seen["num_inference_steps"], seen["guidance"]) == (8, 1.0)
    assert generated(SENSENOVA, validated(web, SENSENOVA))["guidance"] == 4.0


def test_dreamlite_reports_options_unused_without_guidance(web):
    options = {"--guidance": 3.0, "--negative-prompt": "blur"}
    messages = invocation(web, DREAMLITE, options, "dreamlite-mobile").validate()
    assert any(m.startswith("Guidance is ignored") for m in messages)
    assert any(m.startswith("--negative-prompt is ignored") for m in messages)
    assert invocation(web, DREAMLITE, options).validate() == []
    edit = {"references": [upload(web)]}
    messages = invocation(web, DREAMLITE_EDIT, {"--guidance": 1.0, "--image-guidance": 2.0}, **edit).validate()
    assert any(m.startswith("--image-guidance is ignored") for m in messages)


def test_dreamlite_edit_takes_one_image_and_follows_its_size(web):
    image = upload(web, (96, 64))
    args = validated(web, DREAMLITE_EDIT, {"--image-guidance": 1.5}, references=[image])
    seen = generated(DREAMLITE_EDIT, args)
    assert Path(seen["image_path"]).name == image
    assert (seen["width"], seen["height"], seen["image_guidance"]) == (96, 64, 1.5)
    with pytest.raises(InvocationError, match="up to 1"):
        invocation(web, DREAMLITE_EDIT, references=[image, image])
    with pytest.raises(InvocationError, match="greater than 0"):
        invocation(web, DREAMLITE_EDIT, {"--image-guidance": 0}, references=[image])


def test_ideogram_edit_follows_the_first_reference_unless_sized(web):
    references = {"references": [upload(web, (512, 512)), upload(web, (300, 300))]}
    seen = generated(IDEOGRAM_EDIT, validated(web, IDEOGRAM_EDIT, **references))
    assert (seen["width"], seen["height"], seen["snapback"]) == (None, None, True)
    assert len(seen["image_paths"]) == 2
    options = {"--width": "768", "--height": "512", "--no-snapback": True}
    seen = generated(IDEOGRAM_EDIT, validated(web, IDEOGRAM_EDIT, options, **references))
    assert (seen["width"], seen["height"], seen["snapback"]) == (768, 512, False)
    with pytest.raises(InvocationError, match="both width and height"):
        invocation(web, IDEOGRAM_EDIT, {"--width": "768"}, **references).validate()
    with pytest.raises(InvocationError):
        invocation(web, IDEOGRAM_EDIT).validate()


# ---------- Iris LoRAs ----------


def test_iris_few_step_lora_runs_its_own_steps(web, tmp_path):
    metadata = {"extra": json.dumps({"turbo_steps": 4, "shift": 4.0})}
    options = {"--guidance": 3.0}
    job = with_lora(web, tmp_path, IRIS, options, "iris-3b-base", metadata=metadata)
    args = job.parse()
    job.adapter.validate(args)
    assert any(m.startswith("--guidance is ignored") for m in args.web_messages)
    assert generated(IRIS, args, few_step=(4, 4.0))["num_inference_steps"] is None
    assert generated(IRIS, args, few_step=None)["num_inference_steps"] == 100
    args.web_provided_flags.add("--steps")
    args.steps = 6
    assert generated(IRIS, args, few_step=(4, 4.0))["num_inference_steps"] == 6


def test_iris_forwards_loras(web, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(importlib.import_module("mflux.models.iris.variants"), "Iris", lambda **kw: seen.append(kw))
    ADAPTERS[IRIS].load(with_lora(web, tmp_path, IRIS, model="iris-3b-base").parse())
    assert [Path(p).name for p in seen[0]["lora_paths"]] == ["lora0.safetensors"]
    assert seen[0]["bake_lora"] is False


# ---------- SSD streaming ----------


@pytest.mark.parametrize("command", STREAMING)
def test_ssd_stream_rejects_quantizing_while_loading(web, command):
    with pytest.raises(InvocationError, match="cannot quantize"):
        invocation(web, command, {"--ssd-stream": True, "--quantize": "8"}).validate()
    for quantize in ({}, {"--quantize": "bf16"}, {"--quantize": "none"}):
        invocation(web, command, {"--ssd-stream": True, **quantize}).validate()


def test_ssd_stream_never_bakes_loras(web, tmp_path):
    with pytest.raises(InvocationError, match="cannot bake"):
        with_lora(web, tmp_path, ZIMAGE_TURBO, {"--ssd-stream": True}).validate()
    with_lora(web, tmp_path, ZIMAGE_TURBO, {"--ssd-stream": True, "--bake-lora": False}).validate()
    job = with_lora(web, tmp_path, QWEN21, {"--ssd-stream": True})
    args = job.parse()
    job.adapter.validate(args)
    assert args.bake_lora is False
    assert any("separate layer" in m for m in args.web_messages)


def test_zimage_ssd_stream_excludes_compute_precision(web):
    with pytest.raises(InvocationError, match="compute precision"):
        invocation(web, ZIMAGE_TURBO, {"--ssd-stream": True, "--compute-precision": "float16"}).validate()


def test_stream_lora_needs_streaming_and_one_lora(web, tmp_path):
    with pytest.raises(InvocationError, match="needs SSD streaming"):
        with_lora(web, tmp_path, MOSS, {"--stream-lora": True}).validate()
    both = {"--ssd-stream": True, "--stream-lora": True}
    with pytest.raises(InvocationError, match="exactly one"):
        invocation(web, MOSS, both).validate()
    with_lora(web, tmp_path, MOSS, both).validate()
    job = with_lora(web, tmp_path, MOSS, both, count=2)
    with pytest.raises(ValueError, match="exactly one"):
        job.adapter.validate(job.parse())


def test_moss_streaming_reports_ignored_tiling(web):
    messages = invocation(web, MOSS, {"--ssd-stream": True, "--vae-tiling": True}).validate()
    assert any(m.startswith("--vae-tiling is ignored") for m in messages)


@pytest.mark.parametrize(
    "command,module,class_name",
    [
        (MOSS, "mflux.models.moss_image.cli.moss_image_generate", "MOSSImage"),
        (QWEN21, "mflux.models.qwen21.variants.txt2img.qwen_image_21", "QwenImage21"),
        (ZIMAGE_TURBO, "mflux.models.z_image.cli.z_image_turbo_generate", "ZImage"),
    ],
)
def test_ssd_stream_reaches_the_model_and_the_cache_key(web, monkeypatch, command, module, class_name):
    seen = []
    model = SimpleNamespace(vae=SimpleNamespace(decode_mode=None))
    monkeypatch.setattr(importlib.import_module(module), class_name, lambda **kw: seen.append(kw) or model)
    args, plain = validated(web, command, {"--ssd-stream": True}), validated(web, command)
    ADAPTERS[command].load(args)
    assert seen[0]["ssd_stream"] is True
    assert ModelCacheKey.of(command, args) != ModelCacheKey.of(command, plain)


# ---------- Qwen 2.1 VAE decode ----------


@pytest.mark.parametrize(
    "command,module,class_name",
    [
        (QWEN21, "mflux.models.qwen21.variants.txt2img.qwen_image_21", "QwenImage21"),
        (QWEN21_EDIT, "mflux.models.qwen21.variants.edit.qwen_image_21_edit", "QwenImage21Edit"),
        (QWEN21_CONTROLNET, "mflux.models.qwen21.cli.qwen21_controlnet_generate", "QwenImage21Controlnet"),
    ],
)
def test_qwen21_applies_full_precision_decode(web, monkeypatch, command, module, class_name):
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder

    def fake(**kwargs):
        return SimpleNamespace(vae=SimpleNamespace(decode_mode=VAEBlockDecoder.LOW_MEMORY))

    monkeypatch.setattr(importlib.import_module(module), class_name, fake)
    extra = {"image_inputs": {"--controlnet-image-path": upload(web)}} if command == QWEN21_CONTROLNET else {}
    model = ADAPTERS[command].load(validated(web, command, {"--vae-full-precision": True}, **extra))
    assert model.vae.decode_mode == VAEBlockDecoder.FULL_PRECISION
    assert ADAPTERS[command].load(validated(web, command, **extra)).vae.decode_mode == VAEBlockDecoder.LOW_MEMORY


def test_qwen21_edit_enhances_prompts_without_references(web):
    assert validated(web, QWEN21_EDIT, {"--enhance-prompt": True}).enhance_prompt is True


# ---------- Pre-quantized repositories ----------


def test_parsing_never_touches_the_weights_request_of_a_running_load(web, monkeypatch):
    from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", "sentinel")
    assert invocation(web, ZIMAGE_TURBO).parse().quantize is None
    assert invocation(web, ZIMAGE_TURBO, {"--quantize": "8"}).parse().quantize == 8
    assert invocation(web, ZIMAGE_TURBO, {"--quantize": "bf16"}).parse().quantize == PrequantizedResolution.BF16
    assert invocation(web, ZIMAGE_TURBO, {"--quantize": "none"}).parse().quantize == PrequantizedResolution.UPSTREAM
    assert PrequantizedResolution._cli_request == "sentinel"


def test_quantize_words_are_different_cached_models(web):
    keys = {
        ModelCacheKey.of(ZIMAGE_TURBO, validated(web, ZIMAGE_TURBO, options))
        for options in ({}, {"--quantize": "bf16"}, {"--quantize": "none"}, {"--quantize": "8"})
    }
    assert len(keys) == 4


def test_worker_applies_the_request_and_records_the_repo_per_model(runner, tmp_path):
    from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
    from mflux.utils.generated_image import GeneratedImage

    loads, saved = [], []

    class RepoAdapter(FakeAdapter):
        def load(self, args):
            loads.append((args.quantize, PrequantizedResolution._cli_request, threading.current_thread().name))
            if args.quantize == 8:
                GeneratedImage.weights_repo = "mflux-community/x-mflux-q8"
            return super().load(args)

        def generate(self, model, args, seed, prompt):
            saved.append(GeneratedImage.weights_repo)
            return super().generate(model, args, seed, prompt)

    adapter = RepoAdapter()
    for quantize in (8, None, "bf16", 8):
        # The last run reuses the first model from the two-model cache only if it was kept.
        runner.cache_size = 3
        job = wait(runner.submit(FakeInvocation(adapter, tmp_path, quantize=quantize), {}))
        assert job.status == "done", job.error
    worker = "mflux-web-worker"
    assert loads == [(8, None, worker), (None, "auto", worker), (None, "bf16", worker)]
    assert saved == ["mflux-community/x-mflux-q8", None, None, "mflux-community/x-mflux-q8"]
