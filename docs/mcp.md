# Agent access (MCP)

[← README](../README.md)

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
