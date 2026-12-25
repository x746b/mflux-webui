import importlib
import math
import re
from argparse import Namespace
from pathlib import Path

from mflux.utils.dimension_resolver import DimensionResolver

from mflux.web.x746b_ui.memory import MemoryGuard


class AdapterError(ValueError): ...


class CommandAdapter:
    # Keep loading separate from generation for the runner's cache and callbacks.
    # Commands with an upstream Python facade delegate through SharedCommandAdapter.
    command: str = ""
    module: str = ""
    latent_creator_path: str = ""
    builtin_models: tuple[str, ...] = ()
    default_guidance: float | None = None
    default_scheduler: str | None = None
    passes_pid: bool = True
    generation_args: tuple[str, ...] = ()
    # Arguments the model consumes at load time beyond the shared ones; part of the cache key.
    load_args: tuple[str, ...] = ()
    # Single-image inputs filled only from uploads, keyed by flag, with the form label.
    image_inputs: dict[str, str] = {}
    # Options of this command's parser that the web UI does not offer.
    blocked_flags: frozenset[str] = frozenset()

    def build_parser(self):
        parser = importlib.import_module(self.module).build_parser()
        # Parsing would record what -q asked for in process-wide state that a load on the worker
        # thread reads. Keep the parsed value in args instead; JobRunner applies it when it loads.
        parser.quantize_from_cli = False
        return parser

    def validate(self, args: Namespace) -> None:
        if args.guidance is None and self.default_guidance is not None:
            args.guidance = self.default_guidance
        if self.default_scheduler is not None and "--scheduler" not in args.web_provided_flags:
            args.scheduler = self.default_scheduler

    def load(self, args: Namespace):
        raise NotImplementedError

    def latent_creator(self):
        module_path, name = self.latent_creator_path.rsplit(".", 1)
        return getattr(importlib.import_module(module_path), name)

    def generate(self, model, args: Namespace, seed: int, prompt: str):
        width, height = DimensionResolver.resolve(
            width=args.width, height=args.height, reference_image_path=args.image_path
        )
        kwargs = dict(
            seed=seed,
            prompt=prompt,
            width=width,
            height=height,
            guidance=args.guidance,
            scheduler=args.scheduler,
            image_path=args.image_path,
            num_inference_steps=args.steps,
            image_strength=args.image_strength,
            negative_prompt=args.negative_prompt,
        )
        if self.passes_pid:
            kwargs.update(pid_decode=args.pid_decode, pid_degrade_sigma=args.pid_degrade_sigma)
        kwargs.update({name: getattr(args, name) for name in self.generation_args})
        return model.generate_image(**kwargs)

    @staticmethod
    def lora_kwargs(args: Namespace) -> dict:
        from mflux.cli.parser.parsers import lora_init_kwargs_from_args

        return lora_init_kwargs_from_args(args)

    @staticmethod
    def restricted_config(args: Namespace, registry_key: str, extra_keys: tuple[str, ...] = ()):
        from mflux.models.common.resolution.config_resolution import ConfigResolution

        return ConfigResolution.resolve_restricted(
            args.model, registry_key, model_path=args.model_path, extra_keys=extra_keys, base_model=args.base_model
        )


class SharedCommandAdapter(CommandAdapter):
    command_class: str = ""

    def core_command(self):
        return getattr(importlib.import_module(self.module), self.command_class)

    def validate(self, args: Namespace) -> None:
        self.core_command().validate(args)

    def load(self, args: Namespace):
        return self.core_command().load(args)

    def generate(self, model, args: Namespace, seed: int, prompt: str):
        return self.core_command().generate(model, args, seed, prompt)


def compute_precision(args: Namespace):
    from mflux.models.common.compute_precision import ComputePrecision

    return ComputePrecision.dtype_for(args.compute_precision)


def apply_vae_decode_options(args: Namespace, model):
    # --vae-full-precision switches the VAE's decode mode when the model loads; part of the cache key.
    from mflux.models.common.vae.vae_decode_options import VAEDecodeOptions

    VAEDecodeOptions.apply(args, model)
    return model


def validate_ssd_stream(args: Namespace, bake_message: str | None = None) -> None:
    # Upstream refuses these only when the model loads. LoRA paths are not resolved while a request
    # is validated, so their presence is read from the submitted flags.
    has_loras = "--lora" in args.web_provided_flags
    if getattr(args, "stream_lora", False):
        if not args.ssd_stream:
            raise AdapterError("Stream LoRA needs SSD streaming.")
        if not has_loras or (args.lora_paths and len(args.lora_paths) != 1):
            raise AdapterError("Stream LoRA takes exactly one LoRA.")
    if not args.ssd_stream:
        return
    if isinstance(args.quantize, int):
        raise AdapterError(
            "SSD streaming cannot quantize weights while loading. Leave Quantize on its default, "
            "or choose bf16, none or a folder that is already quantized."
        )
    if has_loras and args.bake_lora:
        if bake_message is None:
            raise AdapterError("SSD streaming cannot bake LoRAs into the weights. Turn off Bake LoRA into weights.")
        args.bake_lora = False
        args.web_messages.append(bake_message)


def qwen21_config(module: str, args: Namespace):
    family = importlib.import_module(module).FAMILY_MODELS
    return CommandAdapter.restricted_config(args, "qwen-image-2.1", family)


def validate_qwen21_turbo(args: Namespace, model_config) -> None:
    # Mirrors upstream Qwen21TurboScheduler.check_args, which reads sys.argv through its parser.
    from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler

    if not Qwen21TurboScheduler.is_turbo(model_config):
        return
    if "--steps" not in args.web_provided_flags:
        # A local Turbo folder matches the base "qwen" step default first.
        args.steps = len(Qwen21TurboScheduler.SIGMA_NODES)
    if args.guidance is not None and args.guidance != 1:
        raise AdapterError(f"Qwen-Image-2.1-Turbo runs without CFG. Got guidance {args.guidance}; use 1.")
    if args.scheduler == "viggle_turbo":
        raise AdapterError("viggle_turbo is the schedule of a LoRA for the base Qwen-Image-2.1, not the Turbo model.")


def validate_viggle(args: Namespace) -> None:
    from mflux.models.qwen21.model.qwen21_scheduler import ViggleTurboScheduler

    if args.scheduler == "viggle_turbo" and args.steps != len(ViggleTurboScheduler.SIGMA_NODES):
        raise AdapterError("The viggle_turbo scheduler requires --steps 6.")


class ValidationErrors:
    """Let upstream's cheap argparse validation report web errors without SystemExit."""

    @staticmethod
    def error(message: str):
        raise AdapterError(message)


class FluxAdapter(CommandAdapter):
    command = "mflux-generate"
    module = "mflux.models.flux.cli.flux_generate"
    latent_creator_path = "mflux.models.flux.latent_creator.flux_latent_creator.FluxLatentCreator"
    builtin_models = ("dev", "schnell", "krea-dev")

    def validate(self, args: Namespace) -> None:
        from mflux.cli.defaults import defaults as ui_defaults

        # Upstream's check: aliases (flux3-...) and repo ids (black-forest-labs/flux-3-image-klein[-base]).
        model_name = None if args.model_path and args.base_model else args.model
        names = (model_name and model_name.rstrip("/").rsplit("/", 1)[-1], args.base_model)
        if any(name and re.search(r"flux[-_]?3(?!\d)", name.lower()) for name in names):
            raise AdapterError(
                "FLUX 3 Image Klein is not supported by mflux-generate. Use mflux-generate-flux3 instead."
            )
        if (args.base_model and "klein" in args.base_model.lower()) or (
            args.model and "flux2-klein" in args.model.lower()
        ):
            raise AdapterError("FLUX.2 Klein is not supported by mflux-generate. Use mflux-generate-flux2 instead.")
        if args.model is None and args.base_model is None:
            raise AdapterError("Choose a model for mflux-generate (dev, schnell, krea-dev or a local checkpoint).")
        if args.guidance is None:
            args.guidance = ui_defaults.GUIDANCE_SCALE

    def load(self, args: Namespace):
        from mflux.models.common.config import ModelConfig
        from mflux.models.flux.variants.txt2img.flux import Flux1

        model_config = ModelConfig.from_name(model_name=args.model, base_model=args.base_model)
        return Flux1(
            model_config=model_config, quantize=args.quantize, model_path=args.model_path, **self.lora_kwargs(args)
        )


class Flux2Adapter(SharedCommandAdapter):
    scheduler_choices = ("flow_match_euler_discrete",)
    command = "mflux-generate-flux2"
    module = "mflux.models.flux2.cli.flux2_generate"
    command_class = "Flux2Command"
    latent_creator_path = "mflux.models.flux2.latent_creator.flux2_latent_creator.Flux2LatentCreator"

    @property
    def builtin_models(self) -> tuple[str, ...]:
        cli = importlib.import_module(self.module)
        return (cli.DEFAULT_MODEL, *cli.FAMILY_MODELS)


class QwenAdapter(SharedCommandAdapter):
    command = "mflux-generate-qwen"
    module = "mflux.models.qwen.cli.qwen_image_generate"
    command_class = "QwenImageCommand"
    latent_creator_path = "mflux.models.qwen.latent_creator.qwen_latent_creator.QwenLatentCreator"
    builtin_models = ("qwen-image",)


class Qwen21Adapter(CommandAdapter):
    command = "mflux-generate-qwen-2.1"
    module = "mflux.models.qwen21.cli.qwen21_generate"
    latent_creator_path = "mflux.models.qwen21.latent_creator.qwen21_latent_creator.Qwen21LatentCreator"
    builtin_models = ("qwen-image-2.1", "qwen-image-2.1-turbo")
    default_guidance = 1.0
    passes_pid = False
    generation_args = ("step_cache_ratio",)

    def validate(self, args: Namespace) -> None:
        super().validate(args)
        validate_qwen21_turbo(args, qwen21_config(self.module, args))
        validate_viggle(args)
        # Like upstream's CLI, which only bakes a streamed run's LoRA when asked to.
        validate_ssd_stream(args, "With SSD streaming the LoRA stays a separate layer instead of being baked in.")

    def load(self, args: Namespace):
        from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

        model = QwenImage21(
            quantize=args.quantize,
            model_path=args.model_path,
            model_config=qwen21_config(self.module, args),
            compute_precision=compute_precision(args),
            small_text_encoder=args.small_text_encoder,
            ssd_stream=args.ssd_stream,
            **self.lora_kwargs(args),
        )
        return apply_vae_decode_options(args, model)


class Qwen21EditAdapter(CommandAdapter):
    scheduler_choices = ("linear", "viggle_turbo")
    command = "mflux-generate-qwen-2.1-edit"
    module = "mflux.models.qwen21.cli.qwen21_edit_generate"
    latent_creator_path = "mflux.models.qwen21.latent_creator.qwen_image21_latent_creator.QwenImage21LatentCreator"
    builtin_models = ("qwen-image-2.1", "qwen-image-2.1-turbo")
    default_guidance = 1.0
    max_references = 10
    reference_hint = (
        "Refer to them as “image 1”, “image 2”, etc. in your prompt. "
        "Leave width and height empty to use the last reference's aspect ratio."
    )
    dimension_step = 32

    def validate(self, args: Namespace) -> None:
        super().validate(args)
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import EDIT_SCHEDULERS

        if args.scheduler not in EDIT_SCHEDULERS:
            raise AdapterError("Qwen-Image-2.1 editing supports linear Euler or viggle_turbo only.")
        validate_qwen21_turbo(args, qwen21_config(self.module, args))
        validate_viggle(args)
        importlib.import_module(self.module).validate_edit_args(ValidationErrors, args, args.image_paths or [])
        if not math.isfinite(args.guidance) or args.guidance < 1:
            raise AdapterError("guidance must be finite and at least 1.")
        width, height = self._dimensions(args)
        creator = self.latent_creator()
        creator.validate_resolution(args.output_resolution)
        if width is None or height is None:
            from mflux.utils.exif_orientation import oriented_size

            reference_width, reference_height = oriented_size(args.image_paths[-1]) if args.image_paths else (1, 1)
            default_width, default_height = creator.dimensions(
                args.output_resolution, reference_width / reference_height
            )
            width = default_width if width is None else width
            height = default_height if height is None else height
        creator.validate(
            width,
            height,
            args.steps,
            len(args.image_paths or []),
        )
        if max(width, height) > 8192:
            raise AdapterError("Resolved dimensions must be at most 8192 pixels.")
        if args.guidance == 1 and args.negative_prompt:
            args.web_messages.append("Negative prompt is ignored when guidance is 1.")

    def load(self, args: Namespace):
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

        model = QwenImage21Edit(
            quantize=args.quantize,
            model_path=args.model_path,
            model_config=qwen21_config(self.module, args),
            compute_precision=compute_precision(args),
            small_text_encoder=args.small_text_encoder,
            **self.lora_kwargs(args),
        )
        return apply_vae_decode_options(args, model)

    def generate(self, model, args: Namespace, seed: int, prompt: str):
        from mflux.utils.prompt_util import PromptUtil

        width, height = self._dimensions(args)
        try:
            return model.generate_image(
                seed=seed,
                prompt=prompt,
                negative_prompt=PromptUtil.read_negative_prompt(args),
                width=width,
                height=height,
                num_inference_steps=args.steps,
                guidance=args.guidance,
                image_paths=args.image_paths or [],
                output_resolution=args.output_resolution,
                use_kv_cache=args.use_kv_cache,
                mask_image=args.mask_image,
                auto_mask=args.auto_mask,
                strength=args.strength,
                use_step_cache=args.use_step_cache,
                step_cache_threshold=args.step_cache_threshold,
                enhance_prompt=args.enhance_prompt,
                verify=args.verify,
                verify_retries=args.verify_retries,
                scheduler=args.scheduler,
            )
        finally:
            # Upstream memoizes text-only encodings for CLI reuse without a size limit.
            MemoryGuard.trim_prompt_cache(model)

    @staticmethod
    def _dimensions(args: Namespace) -> tuple[int | None, int | None]:
        from mflux.utils.scale_factor import ScaleFactor

        width, height = args.width, args.height
        if isinstance(width, ScaleFactor) or isinstance(height, ScaleFactor):
            return DimensionResolver.resolve(
                width=width if width is not None else ScaleFactor(1),
                height=height if height is not None else ScaleFactor(1),
                reference_image_path=args.image_paths[-1] if args.image_paths else None,
            )
        return width, height


class Qwen21ControlnetAdapter(SharedCommandAdapter):
    command = "mflux-generate-qwen-2.1-controlnet"
    module = "mflux.models.qwen21.cli.qwen21_controlnet_generate"
    command_class = "Qwen21ControlnetCommand"
    latent_creator_path = "mflux.models.qwen21.latent_creator.qwen_image21_latent_creator.QwenImage21LatentCreator"
    image_inputs = {
        "--controlnet-image-path": "Control image",
        "--image-path": "Inpaint source",
        "--mask-image": "Inpaint mask",
    }
    dimension_step = 32

    @property
    def builtin_models(self) -> tuple[str, ...]:
        cli = importlib.import_module(self.module)
        return (cli.DEFAULT_MODEL, *cli.FAMILY_MODELS)

    def validate(self, args: Namespace) -> None:
        model_config = self.core_command().validate(args)
        if args.model_path and args.base_model is None:
            from mflux.models.common.resolution.config_resolution import ConfigResolution
            from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler

            # Upstream matches only the ControlNet aliases here, so a Turbo folder would silently
            # fall back to the base ControlNet entry and run Turbo weights on the base schedule.
            named = ConfigResolution.infer_family_member(args.model_path, "qwen-image-2.1", ("qwen-image-2.1-turbo",))
            if named is not None and Qwen21TurboScheduler.is_turbo(named) != Qwen21TurboScheduler.is_turbo(
                model_config
            ):
                raise AdapterError(
                    "This folder looks like Qwen-Image-2.1-Turbo. "
                    "Set Base model to qwen-image-2.1-turbo-controlnet-union to run it with its own schedule."
                )
        validate_qwen21_turbo(args, model_config)
        if args.guidance in (None, 1) and args.negative_prompt:
            args.web_messages.append("Negative prompt is ignored when guidance is 1.")

    def load(self, args: Namespace):
        # Upstream's CLI sets the decode mode after its shared load.
        return apply_vae_decode_options(args, super().load(args))


class Flux3Adapter(CommandAdapter):
    command = "mflux-generate-flux3"
    module = "mflux.models.flux3.cli.flux3_generate"
    latent_creator_path = "mflux.models.flux3.latent_creator.flux3_latent_creator.Flux3LatentCreator"

    @property
    def builtin_models(self) -> tuple[str, ...]:
        cli = importlib.import_module(self.module)
        return (cli.DEFAULT_MODEL, *cli.FAMILY_MODELS)

    def flux3_config(self, args: Namespace):
        cli = importlib.import_module(self.module)
        return self.restricted_config(args, cli.DEFAULT_MODEL, cli.FAMILY_MODELS)

    def validate(self, args: Namespace) -> None:
        if args.guidance is not None and not self.flux3_config(args).supports_guidance:
            args.web_messages.append("Guidance is ignored: the distilled FLUX 3 Image Klein checkpoint has no CFG.")

    def load(self, args: Namespace):
        from mflux.models.flux3.variants import Flux3Klein

        model = Flux3Klein(
            model_config=self.flux3_config(args),
            quantize=args.quantize,
            model_path=args.model_path,
            compute_precision=compute_precision(args),
            **self.lora_kwargs(args),
        )
        return apply_vae_decode_options(args, model)

    def generate(self, model, args: Namespace, seed: int, prompt: str):
        width, height = DimensionResolver.resolve(width=args.width, height=args.height, reference_image_path=None)
        return model.generate_image(
            seed=seed,
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=args.steps,
            guidance=args.guidance,
        )


class Flux3EditAdapter(Flux3Adapter):
    command = "mflux-generate-flux3-edit"
    module = "mflux.models.flux3.cli.flux3_edit_generate"
    max_references = 10
    reference_hint = (
        "Describe the whole result, not just the change. "
        "Leave width and height empty to use the first reference's size."
    )

    def validate(self, args: Namespace) -> None:
        from mflux.models.flux3.latent_creator.flux3_reference_images import MAX_REFERENCES

        if not 1 <= len(args.image_paths or []) <= MAX_REFERENCES:
            raise AdapterError(f"FLUX 3 editing needs 1 to {MAX_REFERENCES} reference images.")
        super().validate(args)

    def load(self, args: Namespace):
        from mflux.models.flux3.variants import Flux3KleinEdit

        model = Flux3KleinEdit(
            model_config=self.flux3_config(args),
            quantize=args.quantize,
            model_path=args.model_path,
            compute_precision=compute_precision(args),
            **self.lora_kwargs(args),
        )
        return apply_vae_decode_options(args, model)

    def generate(self, model, args: Namespace, seed: int, prompt: str):
        image_paths = [Path(p) for p in args.image_paths]
        # Upstream's sizing: "auto" (1x) follows the first prepared reference, other scales its source size.
        width, height = importlib.import_module(self.module)._explicit_size(args.width, args.height, image_paths[0])
        return model.generate_image(
            seed=seed,
            prompt=prompt,
            image_paths=image_paths,
            width=width,
            height=height,
            num_inference_steps=args.steps,
            guidance=args.guidance,
        )


class ZImageAdapter(SharedCommandAdapter):
    command = "mflux-generate-z-image"
    module = "mflux.models.z_image.cli.z_image_generate"
    command_class = "ZImageCommand"
    latent_creator_path = "mflux.models.z_image.latent_creator.ZImageLatentCreator"
    builtin_models = ("z-image", "z-image-turbo")


class ZImageTurboAdapter(SharedCommandAdapter):
    command = "mflux-generate-z-image-turbo"
    module = "mflux.models.z_image.cli.z_image_turbo_generate"
    command_class = "ZImageTurboCommand"
    latent_creator_path = "mflux.models.z_image.latent_creator.ZImageLatentCreator"
    builtin_models = ("z-image-turbo",)

    def validate(self, args: Namespace) -> None:
        super().validate(args)
        validate_ssd_stream(args)
        if args.ssd_stream and args.compute_precision is not None:
            raise AdapterError("SSD streaming cannot be combined with a compute precision for Z-Image Turbo.")


class Krea2Adapter(SharedCommandAdapter):
    command = "mflux-generate-krea2"
    module = "mflux.models.krea2.cli.krea2_generate"
    command_class = "Krea2Command"
    latent_creator_path = "mflux.models.krea2.latent_creator.Krea2LatentCreator"
    builtin_models = ("krea-2",)


class Krea2ControlnetAdapter(SharedCommandAdapter):
    command = "mflux-generate-krea2-controlnet"
    module = "mflux.models.krea2.cli.krea2_controlnet_generate"
    command_class = "Krea2ControlnetCommand"
    latent_creator_path = "mflux.models.krea2.latent_creator.Krea2LatentCreator"
    builtin_models = ("krea-2-controlnet-depth",)
    # The ControlNet deltas are scaled into the weights when the model loads.
    load_args = ("controlnet_path", "controlnet_strength")
    image_inputs = {"--image-path": "Source photo", "--depth-image-path": "Depth map"}


class ErnieImageAdapter(SharedCommandAdapter):
    command = "mflux-generate-ernie-image"
    module = "mflux.models.ernie_image.cli.ernie_image_generate"
    command_class = "ErnieImageCommand"
    latent_creator_path = "mflux.models.ernie_image.latent_creator.ErnieLatentCreator"
    builtin_models = ("ernie-image",)


class ErnieImageTurboAdapter(ErnieImageAdapter):
    command = "mflux-generate-ernie-image-turbo"
    module = "mflux.models.ernie_image.cli.ernie_image_turbo_generate"
    command_class = "ErnieImageTurboCommand"
    builtin_models = ("ernie-image-turbo",)


class Fibo2Adapter(SharedCommandAdapter):
    command = "mflux-generate-fibo2"
    module = "mflux.models.fibo2.cli.fibo2_generate"
    command_class = "Fibo2Command"
    latent_creator_path = "mflux.models.fibo2.latent_creator.fibo2_latent_creator.Fibo2LatentCreator"
    # FIBO-vlm (about 8 GB) would load next to FIBO 2 in the worker; the prompt chat writes captions instead.
    blocked_flags = frozenset({"--expand-prompt"})

    @property
    def builtin_models(self) -> tuple[str, ...]:
        cli = importlib.import_module(self.module)
        return (cli.DEFAULT_MODEL, *cli.FAMILY_MODELS)

    def validate(self, args: Namespace) -> None:
        self.guidance_messages(args, self.core_command().validate(args))

    @staticmethod
    def guidance_messages(args: Namespace, model_config) -> None:
        # Mirrors upstream's warnings, which test sys.argv for the options the user typed.
        from mflux.models.fibo2.cli.fibo2_generate import GUIDANCE_OPTIONS, TURBO_GUIDANCE_WARNING

        if not model_config.supports_guidance and args.guidance is not None and args.guidance > 1.0:
            args.web_messages.append(f"Guidance {args.guidance:g}: {TURBO_GUIDANCE_WARNING}")
        guidance_off = args.guidance <= 1.0 if args.guidance is not None else not model_config.supports_guidance
        for option, entry in GUIDANCE_OPTIONS.items():
            if guidance_off and option in args.web_provided_flags:
                args.web_messages.append(f"{option} is ignored at guidance 1.0: {entry['reason']}")


class Fibo2EditAdapter(Fibo2Adapter):
    command = "mflux-generate-fibo2-edit"
    module = "mflux.models.fibo2.cli.fibo2_edit_generate"
    command_class = "Fibo2EditCommand"
    blocked_flags = frozenset()
    builtin_models = ("fibo2", "fibo2-edit-turbo")
    max_references = 5
    reference_hint = (
        "Refer to several images as <image_1>, <image_2>… in the instruction. "
        "Leave width and height on auto to follow the first image."
    )
    image_inputs = {"--mask-path": "Edit mask"}


class AnimaAdapter(SharedCommandAdapter):
    command = "mflux-generate-anima"
    module = "mflux.models.anima.cli.anima_generate"
    command_class = "AnimaCommand"
    latent_creator_path = "mflux.models.anima.latent_creator.anima_latent_creator.AnimaLatentCreator"

    @property
    def builtin_models(self) -> tuple[str, ...]:
        cli = importlib.import_module(self.module)
        return (cli.DEFAULT_MODEL, *cli.FAMILY_MODELS)

    @property
    def scheduler_choices(self) -> tuple[str, ...]:
        from mflux.models.anima.model.anima_scheduler import AnimaSampler

        return AnimaSampler.NAMES

    def validate(self, args: Namespace) -> None:
        from mflux.models.anima.variants.txt2img.anima import Anima

        model_config = self.core_command().validate(args)
        guidance = Anima.DEFAULT_GUIDANCE.get(model_config.aliases[0]) if args.guidance is None else args.guidance
        if guidance == 1.0 and "--negative-prompt" in args.web_provided_flags:
            args.web_messages.append("Negative prompt is ignored at guidance 1.0 (the Turbo default).")


class MossImageAdapter(SharedCommandAdapter):
    command = "mflux-generate-moss-image"
    module = "mflux.models.moss_image.cli.moss_image_generate"
    command_class = "MOSSImageCommand"
    latent_creator_path = "mflux.models.moss_image.latent_creator.MOSSImageLatentCreator"

    @property
    def builtin_models(self) -> tuple[str, ...]:
        cli = importlib.import_module(self.module)
        return (cli.DEFAULT_MODEL, *cli.FAMILY_MODELS)

    def validate(self, args: Namespace) -> None:
        super().validate(args)
        validate_ssd_stream(args)
        if args.ssd_stream:
            for flag, reason in importlib.import_module(self.module).SSD_STREAM_IGNORED_OPTIONS.items():
                if flag in args.web_provided_flags:
                    args.web_messages.append(f"{flag} is ignored: {reason}")


class IrisAdapter(CommandAdapter):
    command = "mflux-generate-iris"
    module = "mflux.models.iris.cli.iris_generate"
    latent_creator_path = "mflux.models.iris.latent_creator.iris_latent_creator.IrisLatentCreator"

    @property
    def builtin_models(self) -> tuple[str, ...]:
        cli = importlib.import_module(self.module)
        return (cli.DEFAULT_MODEL, *cli.FAMILY_MODELS)

    def iris_config(self, args: Namespace):
        cli = importlib.import_module(self.module)
        return self.restricted_config(args, cli.DEFAULT_MODEL, cli.FAMILY_MODELS)

    def validate(self, args: Namespace) -> None:
        cli = importlib.import_module(self.module)
        if not self.iris_config(args).supports_guidance:
            for flag, option in cli.CONDITIONAL_OPTIONS.items():
                if flag in args.web_provided_flags:
                    args.web_messages.append(f"{flag} is ignored: {option['reason']}")
        elif args.lora_paths:
            # Only the worker has resolved LoRA files, so this notice comes with the job.
            from mflux.models.iris.model.iris_scheduler.iris_few_step_scheduler import IrisFewStepScheduler

            if IrisFewStepScheduler.from_lora_files(args.lora_paths, args.lora_scales) is not None:
                for flag in ("--guidance", "--negative-prompt"):
                    if flag in args.web_provided_flags:
                        args.web_messages.append(f"{flag} is ignored: this few-step LoRA runs without CFG.")
        width, height = DimensionResolver.resolve(width=args.width, height=args.height, reference_image_path=None)
        self.latent_creator().check_size(height=height, width=width)

    def load(self, args: Namespace):
        from mflux.models.iris.variants import Iris

        return Iris(
            model_config=self.iris_config(args),
            quantize=args.quantize,
            model_path=args.model_path,
            **self.lora_kwargs(args),
        )

    def generate(self, model, args: Namespace, seed: int, prompt: str):
        width, height = DimensionResolver.resolve(width=args.width, height=args.height, reference_image_path=None)
        # A few-step LoRA brings its own step count unless the user set one.
        few_step = getattr(model, "few_step", None) is not None
        steps = None if few_step and "--steps" not in args.web_provided_flags else args.steps
        return model.generate_image(
            seed=seed,
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance=args.guidance,
            negative_prompt=args.negative_prompt,
        )


class SenseNovaAdapter(SharedCommandAdapter):
    command = "mflux-generate-sensenova"
    module = "mflux.models.sensenova.cli.sensenova_generate"
    command_class = "SenseNovaCommand"
    latent_creator_path = "mflux.models.sensenova.latent_creator.sensenova_latent_creator.SenseNovaLatentCreator"
    builtin_models = ("sensenova-u1.5",)
    dimension_step = 32


class DreamLiteAdapter(SharedCommandAdapter):
    command = "mflux-generate-dreamlite"
    module = "mflux.models.dreamlite.cli.dreamlite_generate"
    command_class = "DreamLiteCommand"
    latent_creator_path = "mflux.models.dreamlite.latent_creator.dreamlite_latent_creator.DreamLiteLatentCreator"
    builtin_models = ("dreamlite", "dreamlite-mobile")
    dimension_step = 32

    def validate(self, args: Namespace) -> None:
        # Mirrors upstream's warnings, which test sys.argv for the options the user typed.
        cli = importlib.import_module(self.module)
        model_config = self.core_command().validate(args)
        if not model_config.supports_guidance and "--guidance" in args.web_provided_flags:
            args.web_messages.append("Guidance is ignored: DreamLite-mobile is distilled to run without it.")
        if not model_config.supports_guidance or (args.guidance is not None and args.guidance <= 1.0):
            for flag, option in cli.CONDITIONAL_OPTIONS.items():
                if flag in args.web_provided_flags:
                    args.web_messages.append(f"{flag} is ignored at guidance 1.0: {option['reason']}")


class DreamLiteEditAdapter(DreamLiteAdapter):
    command = "mflux-generate-dreamlite-edit"
    module = "mflux.models.dreamlite.cli.dreamlite_edit_generate"
    command_class = "DreamLiteEditCommand"
    max_references = 1
    reference_hint = "The edit runs on a 1024×1024 copy and is saved at the image's own size unless you set one."


class Ideogram46Adapter(SharedCommandAdapter):
    command = "mflux-generate-ideogram4.6"
    module = "mflux.models.ideogram4_6.cli.ideogram4_6_generate"
    command_class = "Ideogram46Command"
    latent_creator_path = "mflux.models.ideogram4_6.latent_creator.Ideogram46LatentCreator"
    builtin_models = ("ideogram-4.6-dev",)


class Ideogram46EditAdapter(Ideogram46Adapter):
    command = "mflux-generate-ideogram4.6-edit"
    module = "mflux.models.ideogram4_6.cli.ideogram4_6_edit_generate"
    command_class = "Ideogram46EditCommand"
    # Upstream limits the references by their total size (about 20 images of 1024x1024), not by count.
    max_references = 10
    reference_hint = (
        "Refer to them as “image 1”, “image 2”, etc. in your prompt. "
        "Leave width and height on auto to follow the first image."
    )

    def validate(self, args: Namespace) -> None:
        # Upstream tests sys.argv for this pair.
        if len(args.web_provided_flags & {"--width", "--height"}) == 1:
            raise AdapterError("Set both width and height, or neither.")
        super().validate(args)


ADAPTERS: dict[str, CommandAdapter] = {
    adapter.command: adapter
    for adapter in (
        FluxAdapter(),
        Flux2Adapter(),
        QwenAdapter(),
        Flux3Adapter(),
        Flux3EditAdapter(),
        Qwen21Adapter(),
        Qwen21EditAdapter(),
        Qwen21ControlnetAdapter(),
        ZImageAdapter(),
        ZImageTurboAdapter(),
        Krea2Adapter(),
        Krea2ControlnetAdapter(),
        ErnieImageAdapter(),
        ErnieImageTurboAdapter(),
        Fibo2Adapter(),
        Fibo2EditAdapter(),
        AnimaAdapter(),
        MossImageAdapter(),
        IrisAdapter(),
        SenseNovaAdapter(),
        DreamLiteAdapter(),
        DreamLiteEditAdapter(),
        Ideogram46Adapter(),
        Ideogram46EditAdapter(),
    )
}


class ModelCacheKey:
    LOAD_FLAGS = ("small_text_encoder", "small_decoder", "vae_full_precision", "ssd_stream", "stream_lora")

    @staticmethod
    def of(command: str, args: Namespace) -> tuple:
        lora_paths = tuple(getattr(args, "lora_paths", None) or ())
        adapter = ADAPTERS.get(command)
        load_args = tuple(getattr(args, name, None) for name in adapter.load_args) if adapter else ()
        # Options every command that has them consumes when the model loads.
        load_args += tuple(bool(getattr(args, name, False)) for name in ModelCacheKey.LOAD_FLAGS)
        # Scales and baking only change the weights when there are LoRAs; keying on them
        # otherwise reloads an identical model whenever the checkbox is toggled.
        return (
            command,
            args.model,
            args.model_path,
            args.base_model,
            args.quantize,
            lora_paths,
            tuple(args.lora_scales or ()) if lora_paths else (),
            bool(args.bake_lora) if lora_paths else None,
            getattr(args, "compute_precision", None),
            bool(getattr(args, "float32", False)),
            load_args,
        )

    @staticmethod
    def describe(key: tuple) -> dict:
        command, model, model_path, base_model, quantize, lora_paths, lora_scales, _, precision, float32, _ = key
        return {
            "command": command,
            "model": model_path and Path(model_path).name or model,
            "base_model": base_model,
            "quantize": quantize,
            "loras": [Path(p).name for p in lora_paths],
            "lora_scales": list(lora_scales),
            "compute_precision": precision,
            "float32": float32,
        }
