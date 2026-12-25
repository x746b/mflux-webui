# Core compatibility and release checks

## Core baseline

`mflux-webui-uno 0.2.5` requires `mflux>=0.25.0,<0.26.0` from PyPI. The
lockfile resolves `mflux 0.25.0`. There is no Git source override, and wheel
metadata declares the same registry dependency. No code or dependency is taken
from the `x746b/mflux` fork at installation time.

Upstream 0.25.0 adds SenseNova-U1.5, DreamLite (generate and edit) and Ideogram 4.6
(generate and edit). Built-in models load pre-quantized `mflux-community` repositories, and
`--quantize` also takes `bf16` and `none`; without it the level follows the Mac's memory.
Z-Image Turbo, Qwen Image 2.1 and MOSS-Image gain `--ssd-stream`, MOSS-Image `--stream-lora`,
Iris LoRAs, and Z-Image Turbo and FLUX.2 klein-9B `--small-text-encoder`. Qwen Image 2.1
decodes its VAE in row strips and gains `--vae-full-precision`. FLUX.2 now has a shared
command class. The SIGTERM handling added to the CLIs is inactive outside their own `main()`,
so the UI's server and cancellation are unaffected.

mflux 0.24 requires Pillow 13 and no longer imports Pillow's private `PIL._typing`,
which made Pillow 13.0.0 fail on Python 3.14.3 under mflux 0.23. The UI's earlier
`pillow<13` cap is therefore replaced by `pillow>=13.0.0,<14`.

Startup checks the core's release series and required files without loading model
weights. An incompatible or incomplete installation produces an error with
registry installation instructions.

The distribution name is `mflux-webui-uno`; the command remains `mflux-webui`.
See [Install and run](install.md) for PyPI and tagged Git release installation, and migration from
the previous `mflux-webui` distribution.

## Package boundaries

- This distribution owns `mflux/web/x746b_ui/` only.
- Neither `mflux/__init__.py` nor `mflux/web/__init__.py` is shipped.
- Model implementation code comes from upstream mflux.
- Geometry-cache retention is limited by UI cleanup after generation; no core
  transformer class is modified or replaced.
- The console command is `mflux-webui`, avoiding another distribution's `mflux-web`.
- Existing output/config locations and `MFLUX_WEB_*` variables are retained.

## Release validation

The package compatibility tests cover bundled assets, the renamed distribution's
console entry point, the installed core's required files, actionable errors for
missing or unsupported core versions, and preserved data locations.

Validation of 0.2.5 against the registry `mflux 0.25.0` core:

- The full automated suite: 694 tests and 19 subtests.
- Ruff lint and formatting checks.
- An HTTP smoke check: all twenty-four command schemas were available, and `/api/validate`
  accepted or rejected settings for the new commands and options as expected.
- Real 512x512 generations on an M5 Max (128 GB) with local weights, through `JobRunner` with
  previews: Z-Image Turbo (plain, 8-bit, SSD streaming), Qwen-Image-2.1-Turbo (plain, SSD
  streaming, full-precision VAE decode) and FLUX.2 klein-9B (8-bit), including cached reuse of
  plain and streamed models. SSD streaming lowered the MLX peak from 31.0 to 9.3 GB (Z-Image
  Turbo) and from 32.6 to 7.2 GB (Qwen-Image-2.1-Turbo).
- Wheel and sdist builds, and a fresh non-editable wheel installation that resolved
  `mflux 0.25.0` from the registry and built all twenty-four schemas.

Not exercised for 0.2.5: real weights for SenseNova, DreamLite, Ideogram 4.6, Iris LoRAs and
MOSS-Image streaming; an actual download of a pre-quantized repository (only which one is
selected was checked); and the Playwright browser smoke test (Chromium was not installed).

Validation of 0.2.4 against the registry `mflux 0.24.0` core:

- The full automated suite: 573 tests and 19 subtests, including model-free tests
  for the five new commands (schemas, built-in models and step defaults, FIBO 2
  caption checks, reference and mask uploads, `--cfg-end` bounds, guidance notices,
  the hidden `--expand-prompt`, the Anima sampler choices, the Iris patch size), the
  small text encoder, small decoder and full-precision decode reaching the model
  constructors, their cache keys, and the VAE-less preview path.
- Ruff lint and formatting checks.
- An HTTP smoke check against the source installation: the server started, all
  nineteen command schemas were available, and `/api/validate` accepted or rejected
  settings for the new commands and options as expected.
- Wheel and sdist builds, strict Twine metadata checks, and a fresh non-editable
  wheel installation that resolved `mflux 0.24.0` and Pillow 13.0.0 from the registry
  and built all nineteen schemas.

- The maintainer installed the source build as a `uv tool`, ran the web UI on
  2026-11-04 and reported it working, including the gallery zoom. Which models and
  options were exercised was not recorded.

Not exercised for 0.2.4 by the automated checks: the Playwright browser smoke test
(Chromium was not installed; the script now also covers the gallery zoom).

Validation of 0.2.3 against the registry `mflux 0.23.0` core, completed so far:

- The full automated suite: 476 tests and 19 subtests, including model-free
  contract tests for the four new commands, Qwen-Image-2.1-Turbo validation, the
  hidden internal `qwen21_turbo` schedule, upload-only image inputs, and cache keys
  for load-time ControlNet strength.
- Ruff lint and formatting checks.
- Browser smoke checks against the source installation covering all fourteen
  command schemas, the Input images slots (upload, validation through
  `/api/validate`, removal, hiding on command switch), the FLUX 3 reference hint,
  prompt chat (mocked), provider preferences, and the gallery.

- Real generation on an M5 Max (128 GB) with local weights, from the source
  installation. Confirmed by saved images and sidecars: FLUX 3 Base text-to-image
  (1024², 50 steps, guidance 3.5, about 101 s, 21.9 GB peak), FLUX 3 distilled
  text-to-image, Qwen-Image-2.1-Turbo text-to-image, the Qwen-Image-2.1-Turbo
  ControlNet with an uploaded control image, Krea 2 and Z-Image Turbo. Reported
  as passing by the maintainer without a retained output: FLUX 3 distilled editing
  and the Krea 2 depth ControlNet with a source photo (Depth Pro estimation).
- Wheel and sdist builds, strict Twine metadata checks, and a fresh non-editable
  wheel installation resolving `mflux 0.23.0` from the registry.

Not exercised with real weights for 0.2.3: Qwen-Image-2.1 base text-to-image and
editing, the base (non-Turbo) Qwen ControlNet and its inpainting mode, FLUX.1,
FLUX.2, Qwen Image, Z-Image (base) and ERNIE-Image.

Validation of 0.2.2 against the registry `mflux 0.22.0` core included:

- The full automated suite, plus focused compatibility checks for stable releases,
  prereleases, development snapshots, and missing installations.
- Ruff lint and formatting checks.
- Browser smoke checks covering all ten command schemas, prompt chat, provider
  preferences, and the gallery, against both the source installation and the
  freshly installed wheel launched outside the checkout. Chat replies were mocked.
- Wheel and sdist builds, strict Twine metadata checks, and a fresh non-editable
  wheel installation resolving `mflux 0.22.0` from the registry without overrides.
- Four offline Z-Image Turbo smoke generations at 256×256 and two steps, including
  cached reuse and cache invalidation when switching between float16 and float32.
  Output images, metadata sidecars, and progress events were checked.
- Three Qwen Image 2.1 editing smoke generations at 256×256 and two steps with
  4-bit weights: text-only editing, an uploaded reference with cached model reuse,
  and a reference with a live LoRA at strength 0.5 and float16 precision requiring
  a model reload. Images, core/UI metadata sidecars, and progress events were checked.

These small generation checks validate execution and cache behavior, not image
quality or real-weight compatibility for every supported model family.
