import logging
import threading
import time
from collections.abc import Callable

from mflux.web.x746b_ui.adapters import ADAPTERS

logger = logging.getLogger("mflux.web")


class FormSchema:
    # Rendered by dedicated widgets (model picker, LoRA list, seed list, image upload) with
    # their own validation in Invocation; never accepted as a plain option value.
    SPECIAL_FLAGS = ("--model", "--lora", "--image", "--image-paths", "--seed")
    # Paths, stdin and output plumbing the server owns. A form must never set these.
    BLOCKED_FLAGS = frozenset(
        {
            "--lora-paths",
            "--lora-scales",
            "--lora-style",
            "--image-path",
            "--mask-image",
            "--depth-image-path",
            "--controlnet-image-path",
            "--controlnet-path",
            "--save-depth-map",
            "--image-strength",
            "--output",
            "--stepwise-image-output-dir",
            "--config-from-metadata",
            "--config-from-conf",
            "-C",
            "--prompt-file",
            "--metadata",
            "--make-conf",
            "--no-metadata",
            "--no-exif",
            "--auto-seeds",
            "--verbose",
        }
    )
    TEXTAREA_FLAGS = ("--prompt", "--negative-prompt", "--auto-mask")
    GROUPS = {
        "basic": ("--prompt", "--negative-prompt", "--width", "--height", "--steps", "--guidance"),
        "model": ("--base-model", "--quantize", "--bake-lora", "--small-text-encoder"),
        "memory": (
            "--low-ram",
            "--mlx-cache-limit-gb",
            "--vae-tiling",
            "--vae-tile-size",
            "--vae-full-precision",
            "--small-decoder",
            "--ssd-stream",
            "--stream-lora",
            "--battery-percentage-stop-limit",
        ),
    }
    LABELS = {
        "--mlx-cache-limit-gb": "MLX cache limit (GB)",
        "--vae-tiling": "VAE tiling",
        "--vae-tile-size": "VAE tile size",
        "--pid-decode": "PiD decode",
        "--pid-degrade-sigma": "PiD degrade sigma",
        "--low-ram": "Low RAM mode",
        "--bake-lora": "Bake LoRA into weights",
        "--battery-percentage-stop-limit": "Battery stop limit (%)",
        "--controlnet-strength": "ControlNet strength",
        "--vae-full-precision": "Full-precision VAE decode",
        "--small-decoder": "Small VAE decoder",
        "--cfg-end": "CFG end (fraction of steps)",
        "--ssd-stream": "Stream weights from SSD",
        "--stream-lora": "Stream LoRA from SSD",
        "--no-snapback": "Keep raw output (no snapback)",
    }

    # Without --quantize, upstream picks a pre-quantized repo by RAM, but only for built-in models.
    QUANTIZE_DEFAULT = "Auto (built-in: by memory)"

    def __init__(self):
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()

    def commands(self, progress: Callable[[str, int, int], None] | None = None) -> list[dict]:
        commands = []
        for index, name in enumerate(ADAPTERS):
            if progress is not None:
                progress(name, index, len(ADAPTERS))
            commands.append(self.command(name))
        return commands

    def command(self, name: str) -> dict:
        with self._lock:
            if name not in self._cache:
                started = time.perf_counter()
                self._cache[name] = FormSchema._build(name)
                logger.info(
                    "Command schema: %s took %.3fs (available=%s)",
                    name,
                    time.perf_counter() - started,
                    self._cache[name].get("available", False),
                )
            return self._cache[name]

    def fields_by_flag(self, name: str) -> dict[str, dict]:
        return {field["flag"]: field for field in self.command(name)["fields"]}

    @staticmethod
    def _build(name: str) -> dict:
        from mflux.cli.capabilities import describe_command
        from mflux.cli.defaults import defaults as ui_defaults

        adapter = ADAPTERS[name]
        described = describe_command(name, adapter.module)
        if described.get("coverage") != "full":
            return {"command": name, "available": False, "error": described.get("error", "not introspectable")}
        fields = []
        for option in described["options"]:
            field = FormSchema._field(option, adapter)
            if field is not None:
                fields.append(field)
        helps = {option["flag"]: option.get("help", "") for option in described["options"]}
        image_inputs = [
            {"flag": flag, "label": label, "help": helps.get(flag, "")} for flag, label in adapter.image_inputs.items()
        ]
        models = [
            {"name": model, "default_steps": ui_defaults.model_inference_steps(model)}
            for model in adapter.builtin_models
        ]
        return {
            "command": name,
            "available": True,
            "description": described.get("description"),
            "traits": described.get("traits", {}),
            "models": models,
            "fields": fields,
            "max_references": getattr(adapter, "max_references", 0),
            "reference_hint": getattr(adapter, "reference_hint", ""),
            "image_inputs": image_inputs,
            "dimension_step": getattr(adapter, "dimension_step", 16),
        }

    @staticmethod
    def _field(option: dict, adapter) -> dict | None:
        flag = option["flag"]
        flags = {flag, *option.get("aliases", [])}
        blocked = FormSchema.BLOCKED_FLAGS | adapter.blocked_flags
        if flags & blocked or option["status"] in ("ignored", "rejected"):
            return None
        field = {
            "flag": flag,
            "label": FormSchema.LABELS.get(flag) or flag.removeprefix("--").replace("-", " ").capitalize(),
            "type": option["type"],
            "default": option.get("parser_default"),
            "help": option.get("help", ""),
            "group": FormSchema._group(flag),
            "status": option["status"],
        }
        if option["status"] == "conditional":
            field["condition"] = f"Honoured when {option['condition']}. {option.get('reason', '')}".strip()
        if flag in FormSchema.SPECIAL_FLAGS:
            field["widget"] = "special"
            return field
        if option.get("nargs"):
            return None
        if flag == "--base-model":
            return {**field, "widget": "select", "choices": list(adapter.builtin_models)}
        if flag == "--scheduler":
            choices = getattr(adapter, "scheduler_choices", None) or FormSchema._schedulers()
            return {**field, "widget": "select", "choices": list(choices)}
        if option["type"] == "bool":
            negative = f"--no-{flag.removeprefix('--')}"
            if negative in option.get("aliases", []):
                field["negative_flag"] = negative
            return {**field, "widget": "checkbox"}
        if flag == "--quantize":
            # "16" is upstream's alias of bf16.
            choices = [choice for choice in option["choices"] if choice != "16"]
            return {**field, "widget": "select", "choices": choices, "default_label": FormSchema.QUANTIZE_DEFAULT}
        if option.get("choices"):
            return {**field, "widget": "select", "choices": option["choices"]}
        if option["type"] in ("int", "float"):
            return {**field, "widget": "number"}
        if option["type"] == "int-or-scale":
            return {**field, "widget": "dimension"}
        if flag in FormSchema.TEXTAREA_FLAGS:
            return {**field, "widget": "textarea"}
        return None

    @staticmethod
    def _group(flag: str) -> str:
        for group, flags in FormSchema.GROUPS.items():
            if flag in flags:
                return group
        return "advanced"

    @staticmethod
    def _schedulers() -> list[str]:
        # Registry names only: the CLI also accepts a dotted import path, which would let a
        # form submission import arbitrary installed modules. qwen21_turbo is internal: the
        # Turbo checkpoint selects it for "linear".
        from mflux.models.common.schedulers import SCHEDULER_REGISTRY

        hidden = ("seedvr2", "qwen21_turbo")
        return [name for name in SCHEDULER_REGISTRY if name.islower() and not name.startswith(hidden)]
