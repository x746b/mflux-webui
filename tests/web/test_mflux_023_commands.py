"""Commands and models added with mflux 0.23: FLUX 3 Image Klein, Qwen-Image-2.1-Turbo and the ControlNets."""

import importlib
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from PIL import Image

from mflux.web.x746b_ui.adapters import ADAPTERS, ModelCacheKey, validate_qwen21_turbo
from mflux.web.x746b_ui.invocation import Invocation, InvocationError
from mflux.web.x746b_ui.schema import FormSchema
from tests.web.test_app import client_for, csrf, make_app, png_bytes

pytestmark = pytest.mark.fast

FLUX3 = "mflux-generate-flux3"
FLUX3_EDIT = "mflux-generate-flux3-edit"
QWEN21 = "mflux-generate-qwen-2.1"
QWEN21_EDIT = "mflux-generate-qwen-2.1-edit"
QWEN21_CONTROLNET = "mflux-generate-qwen-2.1-controlnet"
KREA2_CONTROLNET = "mflux-generate-krea2-controlnet"


@pytest.fixture(scope="module")
def schema():
    return FormSchema()


@pytest.fixture
def web(tmp_path):
    return make_app(tmp_path)


def upload(web, size=(96, 64)) -> str:
    name = f"in{len(list(web.settings.upload_dir.glob('*')))}.png"
    web.settings.upload_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (40, 90, 160)).save(web.settings.upload_dir / name)
    return name


def invocation(web, command, options=None, model=None, **extra):
    payload = {"command": command, "options": {"--prompt": "a teapot", **(options or {})}, **extra}
    if model:
        payload["model"] = {"source": "builtin", "value": model}
    return Invocation.from_payload(payload, web.guard, web.schema, web.settings.output_dir / "img")


def validated(web, command, options=None, model=None, **extra):
    job = invocation(web, command, options, model, **extra)
    job.validate()
    args = job.parse()
    job.adapter.validate(args)
    return args


# ---------- Qwen-Image-2.1-Turbo ----------


@pytest.mark.parametrize("command", [QWEN21, QWEN21_EDIT])
def test_turbo_is_a_builtin_model_with_its_eight_step_default(schema, command):
    models = {m["name"]: m["default_steps"] for m in schema.command(command)["models"]}
    assert models == {"qwen-image-2.1": 40, "qwen-image-2.1-turbo": 8}


@pytest.mark.parametrize("command", [QWEN21, QWEN21_EDIT])
def test_turbo_rejects_cfg_and_the_viggle_schedule(web, command):
    with pytest.raises(InvocationError, match="without CFG"):
        invocation(web, command, {"--guidance": 3.0}, "qwen-image-2.1-turbo").validate()
    with pytest.raises(InvocationError, match="not the Turbo model"):
        invocation(web, command, {"--scheduler": "viggle_turbo", "--steps": 6}, "qwen-image-2.1-turbo").validate()


def test_turbo_keeps_explicit_steps_and_defaults_to_its_schedule(web):
    assert validated(web, QWEN21, model="qwen-image-2.1-turbo").steps == 8
    assert validated(web, QWEN21, {"--steps": 4}, model="qwen-image-2.1-turbo").steps == 4


def test_local_turbo_folder_gets_eight_steps_unless_given(web):
    from mflux.models.common.config import ModelConfig

    turbo = ModelConfig.qwen_image_21_turbo()
    args = Namespace(steps=20, guidance=1.0, scheduler="linear", web_provided_flags=set())
    validate_qwen21_turbo(args, turbo)
    assert args.steps == 8
    args = Namespace(steps=20, guidance=1.0, scheduler="linear", web_provided_flags={"--steps"})
    validate_qwen21_turbo(args, turbo)
    assert args.steps == 20


def test_internal_turbo_schedule_is_not_offered(schema):
    for command in ADAPTERS:
        field = schema.fields_by_flag(command).get("--scheduler")
        if field:
            assert "qwen21_turbo" not in field["choices"], command


def test_turbo_loads_the_turbo_checkpoint(web, monkeypatch):
    seen = []
    module = importlib.import_module("mflux.models.qwen21.variants.txt2img.qwen_image_21")
    monkeypatch.setattr(module, "QwenImage21", lambda **kwargs: seen.append(kwargs))
    args = validated(web, QWEN21, model="qwen-image-2.1-turbo")
    ADAPTERS[QWEN21].load(args)
    assert seen[0]["model_config"].model_name == "Qwen/Qwen-Image-2.1-Turbo"


# ---------- FLUX 3 Image Klein ----------


def test_flux1_command_redirects_flux3(web):
    with pytest.raises(InvocationError, match="Use mflux-generate-flux3"):
        Invocation.from_payload(
            {
                "command": "mflux-generate",
                "model": {"source": "hf", "value": "black-forest-labs/flux-3-image-klein"},
                "options": {"--prompt": "a teapot"},
            },
            web.guard,
            web.schema,
            web.settings.output_dir / "img",
        ).validate()


@pytest.mark.parametrize("command", [FLUX3, FLUX3_EDIT])
def test_flux3_schema_hides_rejected_and_ignored_options(schema, command):
    spec = schema.command(command)
    assert [m["name"] for m in spec["models"]] == ["flux3-image-klein", "flux3-image-klein-base"]
    assert [m["default_steps"] for m in spec["models"]] == [16, 50]
    fields = schema.fields_by_flag(command)
    assert not {"--negative-prompt", "--scheduler", "--lora-style", "--image"} & fields.keys()
    assert {"--lora", "--bake-lora", "--compute-precision", "--quantize"} <= fields.keys()
    assert fields["--guidance"]["status"] == "conditional"


def test_flux3_guidance_is_reported_ignored_only_for_the_distilled_model(web):
    assert any("ignored" in m for m in invocation(web, FLUX3, {"--guidance": 4.0}).validate())
    assert not invocation(web, FLUX3, {"--guidance": 4.0}, "flux3-image-klein-base").validate()


@pytest.mark.parametrize(
    "command,class_name", [(FLUX3, "Flux3Klein"), (FLUX3_EDIT, "Flux3KleinEdit")], ids=["flux3", "flux3-edit"]
)
def test_flux3_load_forwards_model_precision_and_loras(web, monkeypatch, command, class_name):
    seen = []
    monkeypatch.setattr(
        importlib.import_module("mflux.models.flux3.variants"), class_name, lambda **kw: seen.append(kw)
    )
    extra = {"references": [upload(web)]} if command == FLUX3_EDIT else {}
    args = validated(
        web, command, {"--compute-precision": "float16", "--quantize": "4"}, "flux3-image-klein-base", **extra
    )
    args.lora_paths, args.lora_scales, args.bake_lora = ["example.safetensors"], [0.5], False
    ADAPTERS[command].load(args)
    assert seen[0]["model_config"].model_name == "black-forest-labs/flux-3-image-klein-base"
    assert seen[0]["compute_precision"] == mx.float16
    assert seen[0]["quantize"] == 4
    assert (seen[0]["lora_paths"], seen[0]["lora_scales"], seen[0]["bake_lora"]) == (
        ["example.safetensors"],
        [0.5],
        False,
    )


def test_flux3_generate_resolves_automatic_size(web):
    args = validated(web, FLUX3)
    seen = []
    ADAPTERS[FLUX3].generate(SimpleNamespace(generate_image=lambda **kw: seen.append(kw)), args, 3, "a teapot")
    assert seen[0] == {
        "seed": 3,
        "prompt": "a teapot",
        "width": 1024,
        "height": 1024,
        "num_inference_steps": 16,
        "guidance": None,
    }


def test_flux3_edit_needs_references_within_upstream_limit(web):
    from mflux.models.flux3.latent_creator.flux3_reference_images import MAX_REFERENCES

    assert ADAPTERS[FLUX3_EDIT].max_references == MAX_REFERENCES
    with pytest.raises(InvocationError, match="At least one init image is required"):
        invocation(web, FLUX3_EDIT).validate()
    args = validated(web, FLUX3_EDIT, references=[upload(web)])
    args.image_paths = args.image_paths * (MAX_REFERENCES + 1)
    with pytest.raises(ValueError, match="1 to 10 reference images"):
        ADAPTERS[FLUX3_EDIT].validate(args)


def test_flux3_edit_follows_first_reference_unless_sized(web):
    first, second = upload(web, (96, 64)), upload(web, (32, 32))
    seen = []
    model = SimpleNamespace(generate_image=lambda **kw: seen.append(kw))
    args = validated(web, FLUX3_EDIT, references=[first, second])
    ADAPTERS[FLUX3_EDIT].generate(model, args, 1, "p")
    assert [p.name for p in seen[0]["image_paths"]] == [first, second]
    assert (seen[0]["width"], seen[0]["height"]) == (None, None)
    args = validated(web, FLUX3_EDIT, {"--width": "2x", "--height": "512"}, references=[first])
    ADAPTERS[FLUX3_EDIT].generate(model, args, 1, "p")
    assert (seen[1]["width"], seen[1]["height"]) == (192, 512)


# ---------- ControlNets and uploaded image inputs ----------


def test_controlnet_inputs_are_upload_slots_never_plain_fields(schema):
    for command, flags in [
        (KREA2_CONTROLNET, ["--image-path", "--depth-image-path"]),
        (QWEN21_CONTROLNET, ["--controlnet-image-path", "--image-path", "--mask-image"]),
    ]:
        spec = schema.command(command)
        assert [i["flag"] for i in spec["image_inputs"]] == flags
        assert all(i["label"] and i["help"] for i in spec["image_inputs"])
        fields = schema.fields_by_flag(command)
        assert not set(flags) & fields.keys()
        assert not {"--controlnet-path", "--save-depth-map"} & fields.keys()
        assert fields["--controlnet-strength"]["label"] == "ControlNet strength"
    with_inputs = (KREA2_CONTROLNET, QWEN21_CONTROLNET, "mflux-generate-fibo2-edit")
    assert all(not schema.command(c)["image_inputs"] for c in ADAPTERS if c not in with_inputs)


def test_image_inputs_become_upload_paths(web):
    depth = upload(web)
    job = invocation(web, KREA2_CONTROLNET, {"--controlnet-strength": 0.7}, image_inputs={"--depth-image-path": depth})
    job.validate()
    args = job.parse()
    assert Path(args.depth_image_path) == web.settings.upload_dir / depth
    assert args.image_path is None and args.controlnet_strength == 0.7
    assert "--depth-image-path" in job.shell_command()


@pytest.mark.parametrize(
    "inputs,message",
    [
        ({"--mask-image": "in0.png"}, "does not take --mask-image"),
        ({"--image-path": "../../etc/passwd"}, "Invalid upload id"),
        ({"--image-path": "missing.png"}, "Upload not found"),
        ({"--image-path": 3}, "must be an upload id"),
        (["in0.png"], "must map flags"),
    ],
)
def test_image_inputs_are_whitelisted_per_command(web, inputs, message):
    upload(web)
    with pytest.raises(InvocationError, match=message):
        invocation(web, KREA2_CONTROLNET, image_inputs=inputs)


def test_text_commands_reject_image_inputs(web):
    with pytest.raises(InvocationError, match="does not take --image-path"):
        invocation(web, QWEN21, image_inputs={"--image-path": upload(web)})


def test_krea2_controlnet_needs_a_photo_or_depth_map(web):
    with pytest.raises(InvocationError, match="--depth-image-path, or --image-path"):
        invocation(web, KREA2_CONTROLNET).validate()


def test_qwen21_controlnet_inpainting_needs_source_and_mask(web):
    with pytest.raises(InvocationError, match="both --image-path and --mask-image"):
        invocation(web, QWEN21_CONTROLNET, image_inputs={"--image-path": upload(web)}).validate()
    inputs = {"--image-path": upload(web), "--mask-image": upload(web)}
    assert invocation(web, QWEN21_CONTROLNET, image_inputs=inputs).validate() is not None


def test_qwen21_turbo_controlnet_runs_its_schedule(web):
    inputs = {"--controlnet-image-path": upload(web)}
    args = validated(web, QWEN21_CONTROLNET, model="qwen-image-2.1-turbo-controlnet-union", image_inputs=inputs)
    assert args.steps == 8
    with pytest.raises(InvocationError, match="without CFG"):
        invocation(
            web, QWEN21_CONTROLNET, {"--guidance": 4.0}, "qwen-image-2.1-turbo-controlnet-union", image_inputs=inputs
        ).validate()


def test_controlnet_strength_is_bounded(web):
    with pytest.raises(InvocationError, match="between 0 and 2"):
        invocation(
            web, KREA2_CONTROLNET, {"--controlnet-strength": 5}, image_inputs={"--depth-image-path": upload(web)}
        )


def test_krea2_controlnet_strength_reloads_the_model(web):
    inputs = {"--depth-image-path": upload(web)}
    weak = validated(web, KREA2_CONTROLNET, {"--controlnet-strength": 0.5}, image_inputs=inputs)
    strong = validated(web, KREA2_CONTROLNET, {"--controlnet-strength": 1.0}, image_inputs=inputs)
    assert ModelCacheKey.of(KREA2_CONTROLNET, weak) != ModelCacheKey.of(KREA2_CONTROLNET, strong)
    assert ModelCacheKey.describe(ModelCacheKey.of(KREA2_CONTROLNET, weak))["command"] == KREA2_CONTROLNET
    # Qwen applies its ControlNet strength per image, so the cached model is reused.
    qwen_inputs = {"--controlnet-image-path": upload(web)}
    weak = validated(web, QWEN21_CONTROLNET, {"--controlnet-strength": 0.5}, image_inputs=qwen_inputs)
    strong = validated(web, QWEN21_CONTROLNET, {"--controlnet-strength": 1.0}, image_inputs=qwen_inputs)
    assert ModelCacheKey.of(QWEN21_CONTROLNET, weak) == ModelCacheKey.of(QWEN21_CONTROLNET, strong)


def test_image_input_uploads_survive_history_clear_while_queued(web):
    client = client_for(web)
    depth = client.post("/api/uploads", files={"file": ("d.png", png_bytes(), "image/png")}, headers=csrf(client))
    depth_id = depth.json()["id"]
    body = {
        "command": KREA2_CONTROLNET,
        "options": {"--prompt": "room"},
        "image_inputs": {"--depth-image-path": depth_id},
    }
    queued = client.post("/api/generate", json=body, headers=csrf(client))
    assert queued.status_code == 200, queued.text
    assert depth_id in web.runner.active_uploads()
    client.delete("/api/jobs", headers=csrf(client))
    assert (web.settings.upload_dir / depth_id).exists()
    web.runner.cancel(queued.json()["id"])
    client.delete("/api/jobs", headers=csrf(client))
    assert not (web.settings.upload_dir / depth_id).exists()


@pytest.mark.parametrize(
    "folder,base_model,outcome",
    [
        ("Qwen-Image-2.1-Turbo", None, "Set Base model to qwen-image-2.1-turbo-controlnet-union"),
        ("Qwen-Image-2.1-Turbo", "qwen-image-2.1-turbo-controlnet-union", 8),
        ("Qwen-Image-2.1", None, 40),
    ],
)
def test_qwen21_controlnet_local_turbo_folder_needs_its_base_model(tmp_path, folder, base_model, outcome):
    (tmp_path / "models" / folder).mkdir(parents=True)
    web = make_app(tmp_path, models_dirs=[tmp_path / "models"])
    payload = {
        "command": QWEN21_CONTROLNET,
        "model": {"source": "local", "value": str(tmp_path / "models" / folder)},
        "options": {"--prompt": "a teapot", **({"--base-model": base_model} if base_model else {})},
        "image_inputs": {"--controlnet-image-path": upload(web)},
    }
    job = Invocation.from_payload(payload, web.guard, web.schema, web.settings.output_dir / "img")
    if isinstance(outcome, str):
        with pytest.raises(InvocationError, match=outcome):
            job.validate()
        return
    job.validate()
    args = job.parse()
    ADAPTERS[QWEN21_CONTROLNET].validate(args)
    assert args.steps == outcome
