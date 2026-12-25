# Maintainer handover

Updated 2026-12-25. This is a project history and starting point for continued
maintenance, not a raw conversation log. [Architecture](architecture.md) describes
execution and [compatibility](compatibility.md) records package boundaries and checks.

## Current state

- `mflux-webui-uno 0.2.5` (2026-12-25, tag `v0.2.5`, published on PyPI) moves to the
  mflux 0.25 core and adds SenseNova, DreamLite and Ideogram 4.6.
- `mflux-webui-uno 0.2.4` (2026-11-04, tag `v0.2.4`, published on PyPI) moves to the
  mflux 0.24 core and adds FIBO 2, FIBO 2 editing, Anima, MOSS-Image, Iris and gallery
  zoom. It also brings the 0.2.3.1 MCP server to PyPI. See
  [compatibility](compatibility.md) for what was validated.
- `mflux-webui-uno 0.2.3.1` (2026-10-19) adds the `mflux-webui-mcp` agent server. It is a
  Git-only release; no PyPI package is built. The MCP server goes to PyPI with 0.2.4
  once it has proven itself in real use.
- `mflux-webui-uno 0.2.3` (mflux 0.23) was released on 2026-10-18; see the
  section below and [compatibility](compatibility.md) for what was validated.
- `mflux-webui-uno 0.2.2` was published on PyPI on 2026-10-11. The executable is
  `mflux-webui`, and its namespace is `mflux.web.x746b_ui`.
- Core dependency: `mflux>=0.22.0,<0.23.0`, with `0.22.0` in `uv.lock`. There is no
  Git dependency override and no dependency on the original `x746b/mflux` fork. This is the
  supported core baseline, not a claim about the latest upstream core release.
- Release tag `v0.2.2` points to `ba543ef`. Subsequent documentation commits are
  `06cc388` (pipx installation) and `920b59a` (available PyPI options). The handover
  was prepared from `920b59a`; the tag and main therefore differ in documentation.
- The GitHub release description still says PyPI publication is pending. That
  wording is stale; it does not reflect the published PyPI package.
- The 2026-10-18 audit confirmed PyPI still lists 0.2.2 as the latest release.
  Comparing the [GitHub release](https://github.com/x746b/mflux-webui/releases/tag/v0.2.2)
  wheel with the [PyPI release](https://pypi.org/project/mflux-webui-uno/0.2.2/)
  wheel found identical runtime package files. Only `METADATA` and `RECORD`
  differ: GitHub assets were built before the final README edits, while PyPI
  includes the updated README. Different archive hashes do not indicate different
  runtime code. Preserve the published assets and tag.
- The deployment was reported working after installation and a restart from a
  valid directory. No runtime fix was needed for the incident described below.

## Releasing

Update the version in `pyproject.toml` and `uv.lock`, optionally write `docs/releases/vX.Y.Z.md`,
commit, then push the tag `vX.Y.Z`. [`release.yml`](../.github/workflows/release.yml) checks that
the tag matches the version, builds the wheel and source archive, and creates the GitHub release
with SHA-256 checksums. Without a notes file, GitHub generates the notes. It does not run the
tests (they need Apple Silicon) or publish to PyPI. For PyPI, upload the files attached to the
release so both places carry the same ones. Running the workflow by hand only rehearses the build.

## mflux 0.25 update on 2026-12-25 (0.2.5)

The core range moved to `mflux>=0.25.0,<0.26.0`. Added commands: `mflux-generate-sensenova`,
`mflux-generate-dreamlite`, `mflux-generate-dreamlite-edit`, `mflux-generate-ideogram4.6` and
`mflux-generate-ideogram4.6-edit` (twenty-four in total).

Decisions:

- The UI follows upstream's new default: without Quantize, a built-in model loads the
  pre-quantized repository for the Mac's memory. Upstream holds this request in process-wide
  state, so it is applied only on the worker thread; see [architecture](architecture.md).
- `16` is hidden from Quantize because it is an alias of `bf16`.
- `FLUX.2` moved to `SharedCommandAdapter`, now that upstream has `Flux2Command`.
- `--ssd-stream` and `--stream-lora` are load-time cache-key flags. Upstream rejects bad
  combinations only while loading, so `validate_ssd_stream` repeats the checks when a request is
  submitted. For Qwen Image 2.1 a LoRA is left unbaked with a notice, as in upstream's CLI.
- Ideogram 4.6 editing is capped at 10 references in the UI; upstream limits their total size.
- Plain width and height number fields now have the same 8192-pixel cap as the scale-aware ones.
- `--models-dir` must exist: a renamed folder had left only Built-in weights to pick and started
  a 33 GB download. `--no-downloads` turns on the Hub's offline mode and also blocks
  `urlretrieve`, which upstream uses for Depth Pro.
- Not added: training, and `MFLUX_QWEN21_W8A8`, which upstream reads from the environment.

See [compatibility](compatibility.md) for which checks ran.

## mflux 0.24 update on 2026-11-04 (0.2.4)

The core range moved to `mflux>=0.24.0,<0.25.0` and Pillow to `>=13.0.0,<14`
(mflux 0.24 requires Pillow 13 and fixed the import failure that forced the cap).
Added commands: `mflux-generate-fibo2`, `mflux-generate-fibo2-edit`,
`mflux-generate-anima`, `mflux-generate-moss-image` and `mflux-generate-iris`
(nineteen in total).

Decisions:

- FIBO 2, FIBO 2 editing, Anima and MOSS-Image delegate to upstream's command classes
  through `SharedCommandAdapter`. Iris has no such class, so `IrisAdapter` mirrors its
  CLI: the 16-pixel size check and the notice that Turbo ignores steps, guidance and
  negative prompt.
- Upstream warnings that test `sys.argv` (FIBO 2 options ignored at guidance 1,
  guidance on Edit Turbo, Anima's negative prompt at guidance 1) become job messages
  based on `web_provided_flags`.
- FIBO 2's `--expand-prompt` is hidden through a new per-adapter `blocked_flags`.
  Upstream runs FIBO-vlm (about 8 GB) before FIBO 2 loads and frees it; in the worker
  it would sit beside a cached model, outside the memory guard's planning. Supporting
  it needs a pre-load hook in the runner that unloads cached models first.
- FIBO 2 editing takes up to 5 references and an `--mask-path` upload slot. Upstream
  checks the single-image rule for masks and the JSON caption format.
- Anima's `--scheduler` offers only its samplers (`er_sde`, `euler`). MOSS-Image's
  `--uncond-skip-layers` takes a list and stays CLI-only, like other `nargs` options.
- `--small-text-encoder`, `--small-decoder` and `--vae-full-precision` are applied in
  the explicit adapters (FLUX.2, FLUX 3, Qwen 2.1) and by upstream's shared `load`
  (Z-Image, ERNIE-Image, FIBO 2). They change the loaded model, so
  `ModelCacheKey.LOAD_FLAGS` keys them for every command. The FLUX.2 adapter mirrors
  upstream's CLI checks: small text encoder for klein-4B only, no small decoder with PiD.
- The progress preview passes a VAE-less model's sample straight to the image
  conversion, as upstream's stepwise handler does for Iris.
- Also in 0.2.4: the gallery viewer zooms (Fit, 1:1, buttons, pinch or Cmd/Ctrl+wheel
  at the cursor, double-click, drag to pan, `+ - 0 1` keys) and opens the image in a
  new tab. It is plain CSS sizing in a scrolling stage; no image library was added.

See [compatibility](compatibility.md) for which checks ran.

## MCP server on 2026-10-19 (0.2.3.1)

`mflux-webui-mcp` lets AI agents (Claude Code) generate through a running web UI, so
browser previews and agent work share one queue, memory budget and gallery. Agent work
can then continue in other tools, for example placing a result as a GIMP layer.

Decisions:

- The MCP server is an HTTP client of the web UI, not a second generator. Calling the
  `mflux-generate-*` CLIs directly was rejected: separate processes ignore the memory
  budget, compete for the GPU with browser jobs, and write no `.web.json` sidecar.
- The `mcp` SDK (2.x, `MCPServer`) is a regular dependency, not an extra; it mostly
  reuses packages the UI already needs.
- Jobs carry `"source": "mcp"` (validated, 1-32 lowercase characters); the gallery shows
  an Agent badge and `/api/gallery` filters by `q`, `command` and `source`.
- `remix` reruns a gallery image's saved payload, keeping its seed unless told otherwise.
- Naming follows the agreement with the mflux community: web UI PyPI packages are
  named `mflux-webui-<name>`, so this one stays `mflux-webui-uno`; the commands remain
  `mflux-webui` and `mflux-webui-mcp`.

Validated with real generation (Z-Image-Turbo, 4 steps) through a stdio MCP client:
generate with progress and thumbnail, remix with a local init image, source filter.
The gallery badge was not checked in a browser.

## mflux 0.23 update on 2026-10-18 (0.2.3)

The core range moved to `mflux>=0.23.0,<0.24.0`; existing
commands needed no API changes. Added commands: `mflux-generate-flux3`,
`mflux-generate-flux3-edit`, `mflux-generate-qwen-2.1-controlnet` and
`mflux-generate-krea2-controlnet` (fourteen in total). `qwen-image-2.1-turbo` is a
built-in model for Qwen 2.1 text-to-image and editing, and the Turbo ControlNet for
the Qwen ControlNet command.

Decisions:

- Turbo rules (8-step default unless `--steps` was sent, guidance 1, no
  `viggle_turbo`) are mirrored in `validate_qwen21_turbo`, because upstream's
  `check_args` reads `sys.argv` through the parser. `qwen21_turbo` is hidden from
  scheduler choices; upstream maps `linear` to it for Turbo checkpoints.
- ControlNet, depth, inpaint-source and mask images use a generic `image_inputs`
  mechanism: per-adapter whitelisted flags filled only from re-encoded uploads.
  `--controlnet-path` and `--save-depth-map` are blocked (the UI does not register
  the depth-saver callback).
- Krea 2 ControlNet strength is applied at load, so it is in the cache key via
  `load_args`; the Qwen ControlNet strength is per generation and is not.
- `mflux-generate` rejects FLUX 3 names like upstream's CLI.
- A local FLUX 3 Base folder must set `--base-model flux3-image-klein-base`; the
  folder name `black-forest-labs_flux-3-image-klein-base` is not inferred as Base.

- Local folders are recognized by mflux aliases in the folder name (`flux3-klein`,
  `flux3-klein-base`, `Qwen-Image-2.1-Turbo`); Hugging Face names like
  `flux-3-image-klein` are not. The Qwen ControlNet command never infers Turbo from a
  folder name, so the adapter refuses a Turbo-looking folder without
  `--base-model qwen-image-2.1-turbo-controlnet-union`.
- Pillow is capped below 13: Pillow 13.0.0 imports `numbers._IntegralLike`, which
  Python 3.14.3 lacks, so a fresh unlocked install failed on import. mflux 0.23 does
  not bound Pillow itself. Revisit the cap when a 13.x release works on 3.14.
- Also in 0.2.3: the local model list skips folders that are a `--lora-dir`; the
  gallery has multi-select delete (Shift+click ranges) and the viewer's Close
  button sits with the other actions.

See [compatibility](compatibility.md) for which checks ran.

## Release work completed on 2026-10-11

The UI was extracted into this standalone repository on 2026-09-28 from the
combined `x746b/mflux` fork, which is now archived.

The standalone UI moved from a pinned upstream Git revision to the published
mflux 0.22 core. Packaging uses the `mflux-webui-uno` name while retaining the
command, namespace, output directory, configuration paths, and environment
variables. Namespace ownership, packaged assets, installation guidance, and core
compatibility checks were updated. Releases remain UI-only; upstream model code
is not copied or patched.

The ten supported commands remain an explicit registry. Qwen Image, Z-Image,
Z-Image Turbo, Krea 2, ERNIE-Image, and ERNIE-Image Turbo delegate through
`SharedCommandAdapter` to upstream shared command APIs. FLUX.1, FLUX.2, Qwen Image
2.1 text generation, and Qwen Image 2.1 editing retain explicit adapters. Parser
introspection does not automatically enable new upstream commands. Ming and Qwen
ControlNet are outside the UI's supported command set.

Qwen editing follows the relocated 0.22 APIs and supports optional references,
LoRAs, and text-based auto-mask. Manual mask uploads are not implemented;
`--mask-image` is blocked rather than accepting arbitrary filesystem paths.
Metadata options are server-owned; copied CLI commands use `--make-conf`.
Verification results preserve the actual generated seed in events and sidecars.

Generation stays serialized. Cache identity includes compute precision so changing
float16/float32 reloads the model. CLI argument parsing protects temporary
`sys.argv` changes with a lock. Request/authentication/CSRF/path checks and body
and queue limits remain part of the execution boundary.

Prompt assistance supports GPT-6 Luna by default and GPT-6.1 Sol, including
migration of saved older Sol selections. oMLX remains an alternative provider
configured through server environment variables. See the README for exact setup;
no keys belong in this file.

## Historical validation, not rerun for this handover

The release work recorded 399 passing tests and 19 subtests, plus a focused
17-test packaging run. Ruff lint/format checks, wheel and sdist builds, strict
Twine checks, and a fresh non-editable wheel installation passed. The fresh wheel
resolved the registry core without an editable checkout or source override.

Browser smoke checks passed for all ten schemas, assets, chat behavior, provider
preferences, and gallery behavior against source and installed-wheel servers.
Chat responses were mocked; no paid OpenAI API smoke test was performed.

Seven real generation checks used small 256×256 images and two steps:

- Four offline Z-Image Turbo jobs covered generation, cached reuse, and precision
  changes between float16 and float32.
- Three Qwen Image 2.1 edit jobs with 4-bit weights covered text-only generation,
  reference-image generation with cache reuse, and a reference plus live LoRA at
  strength 0.5 with a float16 reload.

Images, core/UI metadata sidecars, and progress events were checked. These tests
establish small-run execution and cache behavior, not output quality, all model
families, or every option combination.

The previous `/tmp` checkout, environments, and temporary validation artifacts
were removed on 2026-10-11. They are not available as reproducible artifacts in
this fresh checkout. The handover checkout is `/tmp/mflux-webui-handover`; it has
no hidden dependency on those deleted environments or outputs. The 2026-10-18 handover audit is read-only apart from these
documentation changes: no dependency installation or fresh tests were performed.

## Operational incident: removed working directory

On 2026-10-11 all command schemas became unavailable after replacing an old tool
installation. The launching shell was still inside the old
`~/.local/share/uv/tools/mflux-webui` environment after uninstall removed it. A
new server inherited that deleted working directory. `lsof` exposed the deleted
location; Transformers failed while resolving `Path("src")` with `ENOENT`.
Changing to an existing directory (`cd ~`) and restarting the server fixed it.

If all schemas fail together after an installation change, check the server's
working directory and restart from a valid location before attributing the error
to parser or model compatibility. Stop the old process before removing its
checkout or environment.

## Viggle investigation on 2026-10-14

This was read-only inspection of the installed core and Hugging Face metadata and
weight headers. No full weights were downloaded and no Viggle generation was
run. Selecting a scheduler alone does not supply distilled model weights.

The six-step v0.3 rank-256 LoRA route was expected to work with a compatible Qwen
Image 2.1 base, strength 1, guidance 1, and LoRA baking disabled. Combining another
compatible LoRA was considered possible, not validated. The four-step full BF16
transformer route would need a combined model folder and a four-step scheduler
with terminal rescaling disabled. The built-in `viggle_turbo` schedule is fixed
at six steps and does not reproduce the exact v0.1 four-step setup. That route
is unimplemented and unvalidated. This investigation is not a feature commitment
or a real-generation validation claim.

## Continue from a fresh checkout

No implementation task remains pending from the previous session. Latest upstream
core availability was not reassessed in this audit; future upgrades are not
assumed compatible. Review [README.md](../README.md) first. On an appropriate Apple
Silicon development machine, the standard commands are:

```bash
uv sync --locked --python 3.14
MFLUX_PRESERVE_TEST_OUTPUT=1 uv run --locked pytest tests
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv build
```

These are instructions, not commands run during this handover. They create/use
an isolated project environment; never substitute system Python installs.
`justfile` offers equivalent recipes. Browser checks use `just browser-install`
and `just browser-test`; installing Chromium is an optional download to perform
only when requested or required by the task. See the README for artifact paths.

For a future runtime release, update the version and lockfile, validate the
changed behavior, inspect built artifacts, and verify a fresh wheel install.
PyPI files cannot be replaced in place: use a new version and leave `v0.2.2`
unchanged. Build, Git push, and PyPI publication are distinct operations; follow
the requested scope and report which were actually completed.
