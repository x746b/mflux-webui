import argparse
import io
import json
import logging
import os
from pathlib import Path

import anyio
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from mflux.web.x746b_ui.webui_client import DEFAULT_URL, STRUCTURED_FLAGS, WebUIClient, WebUIError

INSTRUCTIONS = """\
Generate and edit images with mflux through a running mflux-webui (the user's browser UI on the same Mac).
Jobs queue behind the user's own browser runs and share the web UI's memory budget, and results land in
the same gallery, marked as agent-made.

- Start with list_commands, then describe_command for the options of the command you pick.
- The user often explores prompts in the browser first: list_gallery / get_image find those images, and
  remix reruns one with changes (same seed by default, so the composition stays).
- Results are PNG files on this machine; the returned `path` can be opened directly in other tools
  (e.g. GIMP's open_image, or as a layer). Image inputs (init_image, references, image_inputs) accept a
  local file path or a gallery image name, so a GIMP export can feed an edit or ControlNet command.
- Generation takes from seconds to minutes. generate waits by default; with wait=false use get_job later.
"""
TERMINAL = ("done", "error", "cancelled")


class WebUIMCP:
    def __init__(self, client: WebUIClient):
        self.client = client
        self.server = MCPServer("mflux-webui", instructions=INSTRUCTIONS, log_level="WARNING")
        for tool in (
            self.webui_status,
            self.list_commands,
            self.describe_command,
            self.generate,
            self.remix,
            self.get_job,
            self.list_jobs,
            self.cancel_job,
            self.list_gallery,
            self.get_image,
            self.unload_models,
        ):
            self.server.tool()(tool)

    # ---------- tools ----------

    async def webui_status(self) -> dict:
        """Where the web UI writes images, which model folders it reads, and what the worker is doing now."""
        settings, status = await self._call(lambda: (self.client.settings(), self.client.status()))
        return {"url": self.client.base_url, **settings, "worker": status}

    async def list_commands(self, refresh: bool = False) -> dict:
        """Generation commands with their built-in models and image inputs, plus local models and LoRAs."""
        data = await self._call(lambda: self.client.commands(refresh=refresh))
        commands = []
        for spec in data["commands"]:
            if not spec.get("available", True):
                continue
            commands.append(
                {
                    "command": spec["command"],
                    "description": spec.get("description"),
                    "builtin_models": [model["name"] for model in spec["models"]],
                    "takes_init_image": bool(spec["traits"].get("img2img")),
                    "max_references": spec.get("max_references", 0),
                    "reference_hint": spec.get("reference_hint") or None,
                    "image_inputs": {entry["flag"]: entry["help"] for entry in spec.get("image_inputs", [])},
                    "lora": bool(spec["traits"].get("lora")),
                }
            )
        return {
            "commands": commands,
            "local_models": [model["name"] for model in data["local_models"]],
            "local_loras": [lora["name"] for lora in data["local_loras"]],
        }

    async def describe_command(self, command: str, include_memory_options: bool = False) -> dict:
        """Options a command accepts in generate(options=...): flag, type, default, choices and help.

        --model, --seed, --lora, --image and --image-paths are not options; use generate's model, seeds,
        loras, init_image and references parameters.
        """
        spec = await self._call(lambda: self.client.command_spec(command))
        options = []
        for field in spec["fields"]:
            if field["flag"] in STRUCTURED_FLAGS or (field["group"] == "memory" and not include_memory_options):
                continue
            entry = {"flag": field["flag"], "type": field["type"], "help": field["help"]}
            for key in ("default", "choices", "condition"):
                if field.get(key) not in (None, "", []):
                    entry[key] = field[key]
            options.append(entry)
        return {
            "command": command,
            "builtin_models": [model["name"] for model in spec["models"]],
            "dimension_step": spec.get("dimension_step"),
            "max_references": spec.get("max_references", 0),
            "reference_hint": spec.get("reference_hint") or None,
            "image_inputs": {entry["flag"]: entry["help"] for entry in spec.get("image_inputs", [])},
            "options": options,
        }

    async def generate(
        self,
        command: str,
        prompt: str,
        model: str | None = None,
        options: dict | None = None,
        seeds: list[int] | None = None,
        loras: list[dict] | None = None,
        init_image: str | None = None,
        init_strength: float | None = None,
        references: list[str] | None = None,
        image_inputs: dict[str, str] | None = None,
        wait: bool = True,
        timeout_seconds: int = 1800,
        thumbnail: bool = True,
        ctx: Context | None = None,
    ) -> list:
        """Queue an image generation in the web UI and (by default) wait for the result.

        model: a local model folder name (see list_commands), a built-in model name, or a HuggingFace repo.
        options: other CLI flags, e.g. {"--steps": 8, "--width": 1344, "--height": 768, "--guidance": 4}.
        seeds: one image per seed; omitted means a random seed.
        loras: [{"path": "<local LoRA name or path>", "scale": 1.0}].
        init_image / references / image_inputs values: a local file path or a gallery image name.
        image_inputs maps a command's extra image flags (e.g. --controlnet-image-path, --mask-image) to images.
        Returns the job, with absolute paths of the saved PNGs, and a thumbnail of the first image.
        """
        payload = await self._call(
            lambda: self.client.build_payload(
                command, prompt, options, model, seeds, loras, init_image, init_strength, references, image_inputs
            )
        )
        return await self._run(payload, wait, timeout_seconds, thumbnail, ctx)

    async def remix(
        self,
        name: str,
        prompt: str | None = None,
        options: dict | None = None,
        model: str | None = None,
        seeds: list[int] | None = None,
        loras: list[dict] | None = None,
        init_image: str | None = None,
        init_strength: float | None = None,
        references: list[str] | None = None,
        image_inputs: dict[str, str] | None = None,
        wait: bool = True,
        timeout_seconds: int = 1800,
        thumbnail: bool = True,
        ctx: Context | None = None,
    ) -> list:
        """Rerun the settings of a gallery image (e.g. a preview the user made in the browser) with changes.

        Anything not given keeps the original value. seeds defaults to the image's own seed, so the
        composition stays; pass [] for a random seed. options are merged into the original options.
        Typical use: same prompt and seed at a higher resolution or more steps for the final render.
        """

        def build() -> dict:
            sidecar = self.client.image_metadata(name).get("web")
            if not sidecar or not sidecar.get("payload"):
                raise WebUIError(f"{name} has no saved web UI settings to remix; use generate instead")
            base = sidecar["payload"]
            if seeds is None and sidecar.get("seed") is not None:
                base = {**base, "seeds": [sidecar["seed"]]}
            return self.client.build_payload(
                base["command"], prompt, options, model, seeds, loras, init_image, init_strength, references,
                image_inputs, base=base,
            )  # fmt: skip

        payload = await self._call(build)
        return await self._run(payload, wait, timeout_seconds, thumbnail, ctx)

    async def get_job(
        self, job_id: str, wait: bool = False, timeout_seconds: int = 1800, thumbnail: bool = False,
        ctx: Context | None = None,
    ) -> list:  # fmt: skip
        """A job's status, messages and saved image paths; wait=true blocks until it finishes."""
        if wait:
            snapshot = await self._wait(job_id, timeout_seconds, ctx)
        else:
            snapshot = await self._call(lambda: self.client.job(job_id))
        return await self._result(snapshot, thumbnail)

    async def list_jobs(self, limit: int = 10) -> dict:
        """Recent jobs in the web UI (browser and agent), newest first. History lasts until the server restarts."""
        jobs = (await self._call(lambda: self.client.get("/api/jobs")))["jobs"][: max(limit, 1)]
        return {"jobs": [self._job_summary(job) for job in jobs]}

    async def cancel_job(self, job_id: str) -> dict:
        """Cancel a queued or running job."""
        return await self._call(lambda: self.client.cancel(job_id))

    async def list_gallery(
        self,
        limit: int = 20,
        offset: int = 0,
        query: str | None = None,
        command: str | None = None,
        source: str | None = None,
    ) -> dict:
        """Saved images, newest first. query matches prompt text; source is "web" (browser) or "mcp" (agent)."""
        data = await self._call(lambda: self.client.gallery(min(limit, 200), offset, query, command, source))
        for item in data["items"]:
            item["path"] = str(self.client.image_path(item["name"]))
            if item.get("prompt") and len(item["prompt"]) > 300:
                item["prompt"] = item["prompt"][:300] + "…"
        return data

    async def get_image(self, name: str, thumbnail: bool = True, max_size: int = 768) -> list:
        """A gallery image's path, generation metadata and saved web UI settings, plus a thumbnail."""
        data = await self._call(lambda: self.client.image_metadata(name))
        result = {"name": name, "path": str(self.client.image_path(name)), **data}
        content: list = [json.dumps(result, indent=1, default=str)]
        if thumbnail:
            content.append(await self._thumbnail(name, max_size))
        return content

    async def unload_models(self) -> dict:
        """Free the models the web UI keeps loaded (after the current job, if one is running)."""
        return await self._call(lambda: self.client.post("/api/models/unload"))

    # ---------- helpers ----------

    async def _call(self, function):
        try:
            return await anyio.to_thread.run_sync(function)
        except WebUIError as exc:
            raise ToolError(str(exc)) from exc

    async def _run(self, payload: dict, wait: bool, timeout_seconds: int, thumbnail: bool, ctx: Context | None) -> list:
        snapshot = await self._call(lambda: self.client.submit(payload))
        if wait:
            snapshot = await self._wait(snapshot["id"], timeout_seconds, ctx)
        return await self._result(snapshot, thumbnail and wait)

    async def _wait(self, job_id: str, timeout_seconds: int, ctx: Context | None) -> dict:
        def on_event(event: dict) -> None:
            if ctx is None:
                return
            kind = event.get("type")
            if kind == "progress":
                message = f"seed {event.get('seed')}: step {event['step']}/{event['total']}"
                progress, total = event["step"], event["total"]
            elif kind in ("queued", "loading", "loaded", "decoding", "image"):
                model = event.get("model")
                detail = model.get("model") if isinstance(model, dict) else model or event.get("name")
                message = f"{kind} {detail or ''}".strip()
                progress, total = 0, None
            else:
                return
            try:
                anyio.from_thread.run(ctx.report_progress, progress, total, message)
            except Exception:  # noqa: BLE001 -- progress is best effort; the client may not ask for it
                pass

        return await self._call(lambda: self.client.wait(job_id, max(timeout_seconds, 1), on_event))

    async def _result(self, snapshot: dict, thumbnail: bool) -> list:
        summary = self._job_summary(snapshot)
        if snapshot["status"] not in TERMINAL:
            summary["note"] = "Still running; call get_job with wait=true to wait for it."
        content: list = [json.dumps(summary, indent=1)]
        if thumbnail and snapshot["images"]:
            content.append(await self._thumbnail(snapshot["images"][0], 512))
        return content

    def _job_summary(self, snapshot: dict) -> dict:
        summary = {key: snapshot.get(key) for key in ("id", "command", "status", "source", "error", "messages")}
        summary["images"] = [{"name": name, "path": str(self.client.image_path(name))} for name in snapshot["images"]]
        if snapshot.get("started_at") and snapshot.get("finished_at"):
            summary["seconds"] = round(snapshot["finished_at"] - snapshot["started_at"], 1)
        summary["prompt"] = snapshot.get("prompt")
        summary["shell_command"] = snapshot.get("shell_command")
        return summary

    async def _thumbnail(self, name: str, max_size: int) -> Image:
        def render() -> bytes:
            import PIL.Image

            with PIL.Image.open(io.BytesIO(self.client.image_bytes(name))) as image:
                image = image.convert("RGB")
                image.thumbnail((max_size, max_size))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue()

        return Image(data=await self._call(render), format="jpeg")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MCP server (stdio) that drives a running mflux-webui.")
    parser.add_argument("--url", default=os.environ.get("MFLUX_WEBUI_URL", DEFAULT_URL), help=f"mflux-webui address (default: $MFLUX_WEBUI_URL or {DEFAULT_URL}).")  # fmt: off
    parser.add_argument("--api-key-file", type=Path, default=None, help="Read the web UI API key from this file (default: $MFLUX_WEB_API_KEY, if set).")  # fmt: off
    return parser


def main() -> None:
    args = build_parser().parse_args()
    # stdout carries the MCP protocol; keep per-request httpx logging off stderr too.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    api_key = os.environ.get("MFLUX_WEB_API_KEY")
    if args.api_key_file is not None:
        api_key = args.api_key_file.expanduser().read_text().strip()
    WebUIMCP(WebUIClient(args.url, api_key)).server.run("stdio")


if __name__ == "__main__":
    main()
