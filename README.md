# mflux-webui

A standalone browser UI for [mflux](https://github.com/mflux-community/mflux), with local image generation, a gallery, and optional oMLX/OpenAI prompt assistance. This repository contains only the UI and its supporting assets and tests.

I built the UI because I wanted to try new prompts without typing long commands each time. Pick a model, write a prompt, and press **Generate**. The forms are built from the supported CLI commands' options, and requests are validated by those commands' own argument parsers. With model caching enabled, weights stay loaded between runs so repeated generations can skip the loading step.

The optional prompt assistant helps develop ideas using local oMLX inference or the OpenAI API. A startup progress bar shows which command options or local files are being loaded, while the gallery keeps generated images and their settings easy to revisit.

### How it works

```mermaid
flowchart LR
    A["You choose a model<br/>and write a prompt"] --> B["Web UI<br/>Checks settings and queues the job"]
    B --> C["Upstream mflux<br/>Generates the image on your Mac"]
    C --> D["Image + saved settings<br/>View, download or reuse in the gallery"]
    E["Optional prompt assistant<br/>Local oMLX or OpenAI"] -.->|Suggests prompt text| A
```

- **The browser is the control panel.** Pick models and LoRAs, edit prompts, and watch generation progress.
- **mflux runs the image generation locally.** The UI validates settings using mflux's command parsers and calls its Python API in a background worker.
- **Your images stay in the output folder you choose.** The gallery reads them and their saved settings from disk.
- **Chat is optional.** Choose local oMLX or the OpenAI API to help with prompt ideas. OpenAI chat sends submitted conversation text to OpenAI; image generation still runs locally.
- **The CLI remains available.** Each job shows an equivalent command you can copy into a terminal.

For the frontend, API, worker, and execution diagrams, see [Architecture](https://github.com/x746b/mflux-webui/blob/main/docs/architecture.md).

### A look at the UI

![Generate page with the local oMLX prompt assistant](https://raw.githubusercontent.com/x746b/mflux-webui/main/docs/Screenshot-1.png)

*Generate with the local oMLX prompt assistant. Generation controls are on the left; the result and equivalent CLI command are on the right. Use **Copy CLI command** to take a run back to the terminal. The top bar shows worker status and memory use, with an **Unload** button when a cached model can be released.*

![Generate page with the OpenAI prompt assistant](https://raw.githubusercontent.com/x746b/mflux-webui/main/docs/Screenshot-2.png)

*The same prompt assistant connected to OpenAI, with GPT-6 Luna and GPT-6.1 Sol available. **Use this prompt** transfers a suggestion into the generation form. Each provider keeps its own conversation and draft.*

![Gallery](https://raw.githubusercontent.com/x746b/mflux-webui/main/docs/Screenshot-3.png)

*The gallery. Open an image to inspect its generation settings, download it, or use **Reuse settings** to restore its options and seed in the form.*

![Image generated with the standalone UI and local prompt assistant](https://raw.githubusercontent.com/x746b/mflux-webui/main/docs/Screenshot-samples-1.png)

*A sample generated with the standalone package using Krea 2, a LoRA, and the local oMLX prompt assistant.*

---

### Install and run

The distribution is named **mflux-webui-uno**, version **0.2.5**. The command remains `mflux-webui`. This release requires Apple Silicon, Python 3.12 or newer, and the published `mflux 0.25.x` core from PyPI; no Git override or mflux fork is required.

Install or update to the tagged Git release:

```bash
uv tool install --force --refresh --python 3.14 \
  "mflux-webui-uno @ git+https://github.com/x746b/mflux-webui@v0.2.5"
```

To install from PyPI with `uv`:

```bash
uv tool install --force --refresh --python 3.14 mflux-webui-uno
```

Alternatively, install from PyPI with `pipx`. This assumes Python 3.14 and [pipx](https://pipx.pypa.io/latest/how-to/install-pipx.html) are already available:

```bash
pipx install --python python3.14 mflux-webui-uno
```

`pipx` creates an isolated environment and installs the required mflux core automatically. Run the same `mflux-webui` command shown below; update later with `pipx upgrade mflux-webui-uno`.

If you previously installed the distribution named `mflux-webui` with `uv tool`, first run `uv tool uninstall mflux-webui`, then install `mflux-webui-uno` as above. The executable name, configuration, generated images, and model directories remain the same. Remove any old `--with "mflux @ git+..."` override from your installation command so the registry dependency can be resolved normally.

#### Run

```bash
mflux-webui --models-dir ~/AI/models/diffusers --lora-dir ~/AI/models/diffusers/_LoRAs_ --output-dir ~/AI/mflux-web/outputs --max-memory-gb 110 --cache-size 0
```

Then open http://127.0.0.1:8001.

Adjust the paths and memory budget to suit your machine. The example uses `--cache-size 0` to unload weights after each run; omit it to keep a model cached for repeated generations.

`--models-dir` is the folder where you keep downloaded checkpoints. Each subfolder shows up under Weights → Local folder. The server does not start if the folder is missing. Add `--no-downloads` to use only files already on this Mac: a job that needs anything else stops with an error instead of fetching it. Generated images land in `--output-dir`, each with a small JSON file holding its settings; that is what the gallery reads.

---

### News

- **Gallery zoom:** inspect details in the image viewer with Fit, 1:1, zoom buttons, pinch and drag, or open the image in a new tab.
- **mflux 0.25 models:** SenseNova-U1.5 (pixel-space text-to-image), DreamLite (a small model for text-to-image and one-image edits, base and 4-step mobile), and Ideogram 4.6 dev for text-to-image and edits with reference images. Iris now takes LoRAs, the small text encoder also works with Z-Image Turbo and FLUX.2 klein-9B, and **Stream weights from SSD** runs Z-Image Turbo, Qwen Image 2.1 and MOSS-Image with a fraction of the memory.
- **Pre-quantized downloads:** built-in models now load the ready-made `mflux-community` repository of the chosen Quantize level. See **Quantize** below for what the default does.
- **mflux 0.24 models:** FIBO 2 from Bria for text-to-image from plain prompts or JSON captions and for editing 1–5 images with an optional mask, Anima (Turbo, Aesthetic and Base), MOSS-Image (SFT and Base), and Iris-3B, which generates pixels directly without a VAE. FLUX.2 klein-4B and Qwen Image 2.1 get a **Small text encoder** option, FLUX.2 a **Small VAE decoder**, and the strip-decoding models a **Full-precision VAE decode** switch.
- **mflux 0.23 models:** FLUX 3 Image Klein (distilled and Base) for text-to-image and editing with up to 10 references, Qwen-Image-2.1-Turbo in 8 steps, the Krea 2 depth ControlNet, and the Qwen-Image-2.1 ControlNet with inpainting and its Turbo variant. ControlNet, depth and mask images are uploaded in a new **Input images** section.
- **Prompt assistant:** discuss ideas with GPT-6 Luna, GPT-6.1 Sol, or an oMLX model, expand or shorten prompts, and insert suggestions into the generation form. Enable or disable the assistant in Settings.
- **Settings tab:** choose System, Light, or Dark appearance with Orange, Blue, or Teal accents. Select the assistant provider and check its configuration, Hugging Face token status, loaded models, directories, memory limits, and idle unload time.
- **Startup progress:** see which command is loading, followed by model-folder and LoRA scans, with elapsed time and a progress bar. Detailed timings are available in the server log.
- **Easier LoRA selection:** LoRAs sit directly below the model controls and display paths relative to `--lora-dir`. Bake LoRA into weights is unchecked by default.
- **Local weights by default:** starting with `--models-dir` selects Local folder for fresh or reset forms. Saved selections still take precedence.
- **Qwen Image 2.1 editing:** use up to 10 ordered reference images, keep uploads when switching model families, and reuse settings from the gallery.
- **Memory controls:** configure an active-memory budget and idle unloading, monitor memory in the top bar, and unload cached models when needed.

---

### Good to know

- **Prompt assistant.** Enabled by default; uncheck **Enable prompt assistant** in Settings to hide its button and stop active replies in tabs of this browser. Choose OpenAI with GPT-6 Luna (default) or GPT-6.1 Sol, or oMLX with the model configured on the server. **Use current prompt**, **Expand**, **Shorten**, and **Suggest variations** prepare a draft; **Send** starts the request. Replies stream, **Stop** cancels the connection, and **Use this prompt** inserts a suggestion after confirming replacement. Each provider has its own in-memory history and draft, so switching providers does not transfer conversations. Chat clears on reload/navigation; **Clear chat** resets only the selected provider's history and leaves the generation prompt untouched. Settings saves provider/model/style preferences per browser. OpenAI API charges apply; oMLX uses its configured inference server.
- **Settings.** The Settings tab shows whether the server detects a Hugging Face token, with login instructions if needed. This is a local presence check, not a validation of access; tokens are never displayed or stored by the Web UI. Choose System, Light, or Dark appearance and an Orange, Blue, or Teal accent; appearance is saved per browser. Runtime information lists loaded models, model/LoRA/output directories, the effective memory budget, and idle unload time. Use Refresh status to update this snapshot; change server options at startup.
- **Built-in or Local folder.** "Built-in" downloads the model from Hugging Face. With `--models-dir`, fresh or reset forms default to Local folder; set the base model to match the checkpoint (for example `qwen-image-2.1`). Saved form selections take precedence over defaults.
- **Quantize.** With a built-in model, **Auto** loads the `mflux-community` repository that fits this Mac's memory (q3 below 16 GB, q4 below 24, q6 below 36, q8 below 64, otherwise bf16), and a number or `bf16` loads that level. Upstream weights already complete in the Hugging Face cache are used instead of a second download, except where the pre-quantized repository is cached too. `none` always takes the upstream weights. LoRAs baked into quantized weights and models without such a repository (Qwen Image 2.1, SenseNova, DreamLite, Ideogram 4.6) use the upstream weights, quantized while loading if you pick a number. With a **Local folder**, Auto uses the weights as they are. The gallery shows the repository an image came from as `weights_repo`.
- **LoRAs.** The LoRA section is directly below Base model and Quantize. Local choices show paths relative to `--lora-dir`, with numbered labels for duplicate names across directories. Full paths are retained for generation. You can also enter a path, Hugging Face repository, or library name. **Bake LoRA into weights** is unchecked by default; saved settings can restore a previous choice.
- **Sizes.** The small buttons are the usual sizes around 1 megapixel. "More sizes" has wider ratios (16:10, 21:9, 2.39:1, 32:9 and portrait versions), and "Resolution" scales them from 0.5 to 4 MP.
- **Checking details.** The gallery viewer zooms: use **−**, **Fit**, **1:1** and **+** below the image, pinch on the trackpad or ⌘-scroll at the cursor, double-click to toggle fit and close-up, and drag to pan. Keys `+`, `-`, `0` (fit) and `1` (1:1) work while the viewer is open; **↗** opens the full image in a new tab. 1:1 is one image pixel per screen point, like Preview's Actual Size.
- **Gallery cleanup.** Press **Select**, click images (Shift+click selects a range), then **Delete selected**; Esc leaves selection mode. In the image viewer, Close sits with the other actions, and Esc closes it.
- **Several images at once.** Put `1, 2, 3` in Seeds and you get three images from one run.
- **No scrolling to the button.** Generate is also in the top bar, and Cmd/Ctrl+Enter works anywhere in the form.
- **Memory.** The active MLX memory budget defaults to 75% of RAM; set `--max-memory-gb 64` to lower it when other apps or an LLM also need memory. The buffer cache stays capped at 25% of that budget. Jobs stop at callback checkpoints if active memory exceeds the budget, queued jobs are cancelled, and cached models unload. Retained-memory growth also triggers unloading between jobs. This is a soft guard, not a hard process-memory ceiling. The top-bar tooltip shows both limits. Use `--cache-size 0` to unload after every run, or `--idle-unload MINUTES` to change the default 10-minute idle timeout.
- **History.** Recent jobs are kept only in memory and are gone when the server stops. "Clear history" drops finished jobs, unused uploads and saved generation drafts. Appearance and assistant preferences are kept, as are references needed by queued or running jobs. Images in the gallery stay until you delete them there. Use **Clear chat** separately to reset the prompt conversation.
- **Queue capacity.** Up to 16 pending generation jobs can wait behind the running job. Further submissions receive a queue-full message and can be retried later. Each job can still contain several seeds.
- **Supported models.** Text-to-image, plus image-to-image and LoRAs, for FLUX.1, FLUX.2, FLUX 3 Image Klein, Qwen Image, Qwen Image 2.1 (including Turbo), Z-Image, Krea 2, ERNIE-Image, FIBO 2, Anima, MOSS-Image, Iris, SenseNova, DreamLite and Ideogram 4.6 (where the model supports them). FLUX 3, Qwen Image 2.1, FIBO 2, DreamLite and Ideogram 4.6 editing, the Qwen Image 2.1 ControlNet and the Krea 2 depth ControlNet are also available. The UI exposes twenty-four commands; other upstream commands such as Ming, Lens, Ideogram 4, FIBO 1, the FLUX.1 and Z-Image ControlNets, other edit commands, fill and upscaling remain CLI-only.
- **FLUX 3 Image Klein.** Choose **flux3** for text-to-image or **flux3 edit** for 1–10 reference images. The distilled model runs 16 steps and ignores guidance; Base runs 50 steps with guidance (default 3.5) and is much slower. Negative prompts are not supported. Edits work best with a full caption of the result; leave width and height empty to use the first reference's size. Dimensions must be multiples of 16. For a local Base folder, set the base model to `flux3-image-klein-base`; otherwise the folder loads as the distilled model. The weights are gated: accept the license on Hugging Face and log in before the first download. A local folder needs only `transformer/`, `text_encoder/` and `vae/` (about 20 GB); the repository's `model.safetensors`, `ae.safetensors` and NVIDIA `variants/` are not used.
- **FIBO 2.** **fibo2** generates from a plain prompt or a JSON caption, which is checked before the model loads. `fibo2` runs 50 steps with guidance; `fibo2-edit-turbo` runs 4 steps without it. **fibo2 edit** takes 1–5 reference images, referred to as `<image_1>`, `<image_2>`… in the instruction, and an optional **Edit mask** (white marks the region to regenerate; one image only) in **Input images**. **CFG end** stops guidance after that fraction of steps, and **Text images** (on by default) helps rendered text. The CLI's `--expand-prompt` is not offered: it would load the 8 GB FIBO-vlm next to FIBO 2. Use the prompt assistant instead.
- **Anima, MOSS-Image and Iris.** **anima** runs `anima-turbo` (10 steps, guidance 1), `anima-aesthetic` or `anima-base` (30 steps, CFG) with the `er_sde` or `euler` sampler; a negative prompt only works with guidance above 1. **moss image** runs MOSS-Image SFT or Base (50 steps, guidance 3); its LoRAs stay runtime layers unless you tick **Bake LoRA**. **iris** runs Iris-3B Turbo in 4 fixed steps, ignoring steps, guidance and negative prompt; `iris-3b-base` takes all three. A few-step LoRA on the base model runs its own step count without guidance unless you set steps. Iris sizes must be multiples of 16, and it has no VAE options.
- **SenseNova, DreamLite and Ideogram 4.6.** **sensenova** runs 50 steps with guidance 4; with SenseTime's 8-step LoRA set steps to 8 and guidance to 1. **dreamlite** runs `dreamlite` (28 steps, guidance 3.5) or `dreamlite-mobile` (4 steps, no guidance). Both need sizes in multiples of 32. **dreamlite edit** takes one image, edits a 1024×1024 copy and saves the result at the image's own size. **ideogram4.6** runs 12 steps without guidance, negative prompt or LoRAs, from 256 to 8192 pixels per side. **ideogram4.6 edit** takes up to 10 references and follows the first one's size unless you set both width and height; it restores the pixels the edit did not change unless you tick **Keep raw output**. The DreamLite and Ideogram weights are for non-commercial use only; Ideogram's must be accepted on Hugging Face before the first download.
- **Streaming from SSD.** **Stream weights from SSD** (Z-Image Turbo, Qwen Image 2.1 text-to-image, MOSS-Image) keeps only the running layer in memory. It cannot quantize while loading, so leave Quantize on Auto, `bf16` or `none`, or use an already quantized folder. LoRAs stay separate layers. **Stream LoRA from SSD** (MOSS-Image) also streams a single LoRA.
- **Lighter encoders and decoders.** **Small text encoder** swaps the text encoder of FLUX.2 klein-4B (Qwen3-0.6B), FLUX.2 klein-9B (a pruned 5.1B encoder), Z-Image Turbo (Qwen3-1.7B) or Qwen Image 2.1 (Qwen3.5-0.8B) for a smaller one: far less memory and download, slightly different images. It is not available with Qwen editing's auto-mask, prompt enhancement or verification. **Small VAE decoder** (FLUX.2) cannot be combined with PiD decode. FLUX 3, FLUX.2, Z-Image, ERNIE-Image and Qwen Image 2.1 decode in low-memory strips; **Full-precision VAE decode** restores the old full-image decode. These options apply when the model loads, so changing one reloads it.
- **Qwen Image 2.1 Turbo.** Pick `qwen-image-2.1-turbo` in **qwen 2.1** or **qwen 2.1 edit**. It runs its own 8-step schedule without CFG: steps default to 8, guidance must be 1, and `viggle_turbo` is rejected. A local folder whose name contains `Qwen-Image-2.1-Turbo` is recognized; for any other folder name, set the base model to `qwen-image-2.1-turbo`.
- **ControlNets and input images.** **krea2 controlnet** takes a source photo (Depth Pro estimates its depth) or a ready-made depth map, near is white. Its ControlNet strength is applied when the model loads, so changing it reloads the model. **qwen 2.1 controlnet** takes a control image, an inpaint source plus mask, or both; pick `qwen-image-2.1-turbo-controlnet-union` for 8 Turbo steps. With a local Turbo folder, set the base model to `qwen-image-2.1-turbo-controlnet-union`; the folder name alone selects the base ControlNet setup, so the UI stops with a hint instead of running Turbo weights on the base schedule. Images go into the **Input images** section, which appears only for these commands and is cleared when switching commands. They are re-encoded uploads; the UI never accepts filesystem paths for them.
- **Qwen 2.1 editing.** Choose **qwen 2.1 edit**, select your Qwen-Image-2.1 weights, and optionally add up to 10 reference images. Their order matches “image 1”, “image 2”, etc. in your prompt. Leave width and height empty to derive the size from the last reference and the advanced **Output resolution** setting (square when no reference is supplied); explicit dimensions must be multiples of 32. RGBA output is saved as PNG. **Use KV cache** can be disabled in Advanced. Editing requires at least two steps and guidance of 1 or more. LoRAs are supported. Text-based auto-mask is supported; manual mask image uploads are not available in the UI.
- **Quiet console.** The page polls the server all the time. Those requests are only logged with `--log-level debug`.
- **Initial loading.** The Generate page shows the command currently loading, then the model-folder and LoRA scans, with elapsed time and a progress bar. Progress counts completed discovery steps, not estimated time remaining. The server logs how long each command schema takes on its first build, followed by totals for schema setup, model-folder discovery, and LoRA scanning. Shared dependency imports count toward the first command that needs them; later requests reuse cached schemas. If loading fails, the page shows an error and a reload button.

### OpenAI prompt assistant setup

The server reads `OPENAI_API_KEY` from its environment. For a terminal launch, add this line to your `~/.zshrc` using an editor, replacing the placeholder locally:

```bash
export OPENAI_API_KEY="your-api-key"
```

Open a new terminal, then start `mflux-webui` with your usual options. An already-running server must be restarted to inherit the key. Alternatively, export the variable only in the shell used to start the server. Background services need their own environment configuration; the Web UI does not read or execute `~/.zshrc` or load `.env` files.

Keep credentials outside the repository. The browser receives only key-presence status, never the key. Opening the assistant or Settings makes no paid request. Sending a chat message uses your API project; anybody permitted to use this Web UI can use its configured assistant. No image, local model path, or generation prompt is automatically attached. Requests use the Responses API with `store=false`, no tools, low reasoning, and bounded context/output; conversation history is explicitly resent with each turn.

The assistant currently supports `gpt-6-luna` and `gpt-6.1-sol`. Access depends on your API project. Provider errors are shown without exposing provider diagnostics or credentials. Cancelling closes the stream; work already processed may still be billed.

Chat requests have an overall deadline of two minutes for OpenAI and five minutes for oMLX, including model loading and response streaming. A timeout closes the upstream connection and frees the chat slot. Responses are limited to 2 MiB in total, with individual SSE lines and events limited to 256 KiB before JSON parsing. Streaming requests use uncompressed responses so these limits also bound decoding buffers.

Reference: [OpenAI API setup](https://developers.openai.com/api/docs/quickstart) and [streaming responses](https://developers.openai.com/api/docs/guides/streaming-responses).

### oMLX prompt assistant setup

Add these exports to the environment that launches `mflux-webui`, for example in `~/.zshrc`. Replace the key placeholder locally and use the exact model name or alias shown in oMLX:

```bash
export OMLX_API_KEY="your-omlx-api-key"
export OMLX_MFLUX_MODEL="Qwen3.6-35B-A3B-8bit"
# Optional: this is the default API base address.
export OMLX_BASE_URL="http://127.0.0.1:8000/v1"
```

Open a new terminal and restart `mflux-webui`, then choose **oMLX** in Settings → Prompt assistant or in the chat panel. Both the key and model variable are required. oMLX must be running and recognize the configured model. The Web UI inherits exported variables; it does not source `~/.zshrc` or store credentials in the browser.

Plain HTTP is allowed only for loopback addresses or `localhost`; `localhost` is normalized to `127.0.0.1`. For an oMLX server on another machine, use an HTTPS API base URL with a valid certificate. Redirects are not followed.

Both providers share the assistant's instructions, style preferences, prompt actions, and context/output limits. oMLX uses streaming Chat Completions and requests non-thinking replies for responsive prompt editing. Its response timeout allows additional time for local model loading. Opening Settings or the assistant only checks configuration locally; it does not contact the inference server or load models. Missing oMLX configuration or a connection failure never falls back to OpenAI automatically.

The enable switch is a browser preference, not a server access control. Normal Web UI authentication still protects both chat backends. Local inference shares system memory with image generation; mflux does not manage oMLX's model cache.

Reference: [oMLX documentation](https://github.com/jundot/omlx).

### Using it from another machine

Out of the box `mflux-webui` listens only on 127.0.0.1 and has no password, which is fine when you are the only user of your Mac. The simplest way to use it from a laptop is an SSH tunnel, which needs no configuration at all:

```sh
ssh -L 8001:127.0.0.1:8001 you@your-mac
# then open http://127.0.0.1:8001 on the laptop
```

If you do want it on the network, it will not start without an API key. Pass the key through the environment, since command lines are visible to other users on the machine:

```sh
export MFLUX_WEB_API_KEY='something-long-and-random'
mflux-webui --host 0.0.0.0 --models-dir ~/AI/models
```

This is plain HTTP, so for anything beyond your home network put TLS in front. With Tailscale that is `tailscale serve --bg 8001`, plus `--allowed-host your-mac.your-tailnet.ts.net --behind-https` for mflux-webui. Or use `--tls-cert` / `--tls-key` directly.

Whatever you choose, the UI only reads models from `--models-dir` (and LoRAs from `--lora-dir`) and only writes to `--output-dir`. It cannot be pointed at other files on the machine. `mflux-webui --help` lists every option.

Login and bearer-key authentication share failed-attempt throttling. Requests exceeding the authentication or queue limit return HTTP 429 with a `Retry-After` header. Incoming request bodies are limited before parsing: 16 KiB for login/setup, 256 KiB for ordinary JSON requests, 320,000 bytes for chat, and the configured upload size plus 1 MiB of multipart overhead for uploads. The individual uploaded image must still fit `--max-upload-mb`. Oversized bodies return HTTP 413.


### Agent access (MCP)

`mflux-webui-mcp` is an [MCP](https://modelcontextprotocol.io) server that lets an AI agent such as Claude Code drive a running `mflux-webui` over its HTTP API. Agent jobs wait in the same queue as yours, share the memory budget, and land in the same gallery with an **Agent** badge. Typical flow: you try prompts in the browser, then ask the agent to rerun your favourite at full resolution, or to use the result as a layer in GIMP through a GIMP MCP server.

It is part of the `mflux-webui-uno` package from 0.2.4 (Git release 0.2.3.1 first), installed alongside `mflux-webui`. Register it with Claude Code (the web UI must be running):

```sh
claude mcp add mflux-webui -- mflux-webui-mcp
```

It connects to `http://127.0.0.1:8001` by default; use `--url` or `MFLUX_WEBUI_URL` for another address. If the web UI requires an API key, set `MFLUX_WEB_API_KEY` for the MCP server or pass `--api-key-file`.

| Tool | Purpose |
| --- | --- |
| `webui_status` | Output folder, model folders, worker and memory status |
| `list_commands`, `describe_command` | Commands, built-in and local models, LoRAs, and each command's options |
| `generate` | Queue a job and wait for it, with progress; returns PNG paths and a thumbnail |
| `remix` | Rerun a gallery image's settings with changes, keeping its seed by default |
| `get_job`, `list_jobs`, `cancel_job` | Follow, list and cancel jobs |
| `list_gallery`, `get_image` | Find images by prompt text, command or source (`web`/`mcp`); read their settings |
| `unload_models` | Free cached models |

Image inputs (init image, references, ControlNet, depth and mask images) accept a local file path or a gallery image name; the MCP server uploads them like the browser does. Results are returned as absolute paths in `--output-dir`, so other local tools can open them directly.

### Development

For maintainer context, see the [handover history](docs/history_log.md).

```bash
git clone https://github.com/x746b/mflux-webui
cd mflux-webui
uv sync --python 3.14
uv run mflux-webui --models-dir ~/AI/models --lora-dir ~/AI/models/_LoRAs_
MFLUX_PRESERVE_TEST_OUTPUT=1 uv run pytest tests
uv run ruff check src tests
uv build
```

The `justfile` provides equivalent install, run, test, lint, format, and build recipes. Dependencies are isolated in `.venv`; no system Python installation is needed.

For browser checks, run `just browser-install` followed by `just browser-test`. Chromium is kept under `/tmp/mflux-webui-browsers`; screenshots and logs go to the ignored `artifacts/` directory. These checks use mocked chat replies and do not generate images or make paid API requests.

### Packaging and compatibility

The distribution owns only `mflux.web.x746b_ui`. It does not ship `mflux/__init__.py`, `mflux/web/__init__.py`, or any core model code. `mflux` supplies the inference implementation, while this package declares its web dependencies directly. Templates, JavaScript, CSS, and the favicon are included in the wheel.

The `mflux-webui` command is distinct from other packages' `mflux-web` commands. Existing output directories, `MFLUX_WEB_*` server settings, OpenAI/oMLX variables, and browser preferences remain compatible with the original UI. The default output directory stays `~/AI/mflux-web/outputs`.

Qwen geometry and prompt caches are trimmed by the UI after generation; upstream model files are not patched. The adapters depend on mflux APIs that can change, so every core dependency update needs automated checks and real generation testing.

The dependency is `mflux>=0.25.0,<0.26.0` from PyPI, which needs Pillow 13. The lockfile uses the registry release, and wheel installations carry the same version bounds without a source override. Startup checks the installed core's release series and required files and reports an actionable error for incompatible installations.

See [core compatibility and release checks](https://github.com/x746b/mflux-webui/blob/main/docs/compatibility.md) for the tested baseline, package boundaries, and validation details.

### License

MIT for the project and mflux-derived portions; the adapted authentication module also retains its Apache-2.0 notice. See `LICENSE`, `NOTICE`, and `licenses/`.
