# mflux-webui

[![PyPI](https://img.shields.io/pypi/v/mflux-webui-uno)](https://pypi.org/project/mflux-webui-uno/) [![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fx746b%2Fmflux-webui%2Fmain%2Fpyproject.toml)](https://github.com/x746b/mflux-webui/blob/main/pyproject.toml) [![Release](https://img.shields.io/github/v/release/x746b/mflux-webui)](https://github.com/x746b/mflux-webui/releases)

**Generate and edit images on your Mac, from your browser.** A local web UI for [mflux](https://github.com/mflux-community/mflux): pick a model, write a prompt, press **Generate**.

![Generate page with the prompt assistant](https://raw.githubusercontent.com/x746b/mflux-webui/main/docs/Screenshot-1.png)

## Quick start

You need an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/).

```bash
uv tool install --python 3.14 mflux-webui-uno
mflux-webui --models-dir ~/AI/models
```

Open http://127.0.0.1:8001. `--models-dir` is an existing folder with one subfolder per model; leave it out if you have none yet. Built-in models download on first use, often tens of GB; add `--no-downloads` to use only what is already on your Mac.

[Install options and updating →](https://github.com/x746b/mflux-webui/blob/main/docs/install.md)

## Highlights

- **24 mflux commands, one form.** Text-to-image, editing with reference images, ControlNets and LoRAs.
- **Runs locally.** Images and their settings stay in your own folder.
- **Gallery with memory.** Zoom in, then reuse any image's settings and seed.
- **Easy on RAM.** Memory budget, idle unloading, quantized weights and streaming from SSD.
- **Prompt assistant.** Optional help from a local oMLX model or OpenAI.
- **Agent-ready.** An MCP server lets Claude Code and other agents use the same queue and gallery.
- **CLI-friendly.** Every job shows the equivalent `mflux` command.

![Gallery viewer with image settings](https://raw.githubusercontent.com/x746b/mflux-webui/main/docs/Screenshot-2.png)

*Open any gallery image to inspect its settings, download it, or press **Reuse settings** to load them back into the form.*

## Models

FLUX.1 · FLUX.2 · FLUX 3 Image Klein · Qwen Image · Qwen Image 2.1 · Z-Image · Krea 2 · ERNIE-Image · FIBO 2 · Anima · MOSS-Image · Iris · SenseNova · DreamLite · Ideogram 4.6

[Model notes, quantization and memory options →](https://github.com/x746b/mflux-webui/blob/main/docs/models.md)

## Documentation

| Guide | What is inside |
| --- | --- |
| [Install and run](https://github.com/x746b/mflux-webui/blob/main/docs/install.md) | uv, pipx, updating, startup options |
| [Using the UI](https://github.com/x746b/mflux-webui/blob/main/docs/usage.md) | Sizes, seeds, LoRAs, gallery, memory, queue |
| [Models](https://github.com/x746b/mflux-webui/blob/main/docs/models.md) | What each model supports, quantization, SSD streaming |
| [Prompt assistant](https://github.com/x746b/mflux-webui/blob/main/docs/prompt-assistant.md) | OpenAI and oMLX setup |
| [Remote access](https://github.com/x746b/mflux-webui/blob/main/docs/remote-access.md) | SSH tunnel, API key, HTTPS, Tailscale |
| [Agent access (MCP)](https://github.com/x746b/mflux-webui/blob/main/docs/mcp.md) | Tools and Claude Code setup |
| [How it works](https://github.com/x746b/mflux-webui/blob/main/docs/how-it-works.md) | The short version, with a diagram |
| [Architecture](https://github.com/x746b/mflux-webui/blob/main/docs/architecture.md) | Frontend, API, worker and execution flow |
| [Development](https://github.com/x746b/mflux-webui/blob/main/docs/development.md) | Building, testing, packaging |
| [Compatibility](https://github.com/x746b/mflux-webui/blob/main/docs/compatibility.md) | Supported mflux versions and what was tested |
| [News](https://github.com/x746b/mflux-webui/blob/main/docs/news.md) | What changed, by mflux version |

## License

MIT for the project and mflux-derived portions; the adapted authentication module also retains its Apache-2.0 notice. See [LICENSE](https://github.com/x746b/mflux-webui/blob/main/LICENSE), [NOTICE](https://github.com/x746b/mflux-webui/blob/main/NOTICE), and [licenses/](https://github.com/x746b/mflux-webui/tree/main/licenses).
