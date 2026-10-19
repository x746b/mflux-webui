import copy
import json
import time
from collections.abc import Callable
from pathlib import Path

import httpx

DEFAULT_URL = "http://127.0.0.1:8001"
SOURCE = "mcp"
# Flags with dedicated generate() parameters; the web UI builds them from structured payload fields.
STRUCTURED_FLAGS = {
    "--model": "model",
    "--seed": "seeds",
    "--lora": "loras",
    "--image": "init_image",
    "--image-paths": "references",
}


class WebUIError(RuntimeError): ...


class WebUIClient:
    """Talks to a running mflux-webui over its JSON API, the same way the browser does."""

    def __init__(self, base_url: str = DEFAULT_URL, api_key: str | None = None, http: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = http or httpx.Client(base_url=self.base_url, headers=headers, timeout=30)
        self._csrf: str | None = None
        self._settings: dict | None = None
        self._commands: dict | None = None

    # ---------- transport ----------

    def request(self, method: str, path: str, **kwargs) -> httpx.Response:
        unsafe = method in ("POST", "PUT", "PATCH", "DELETE")
        extra_headers = kwargs.pop("headers", None) or {}
        for attempt in range(2):
            headers = dict(extra_headers)
            if unsafe:
                headers["X-MFlux-CSRF"] = self.csrf_token(refresh=attempt > 0)
            try:
                response = self.http.request(method, path, headers=headers, **kwargs)
            except httpx.TransportError as exc:
                raise WebUIError(
                    f"mflux-webui is not reachable at {self.base_url} ({exc}). Start it with `mflux-webui`, "
                    "or point MFLUX_WEBUI_URL at the running instance."
                ) from exc
            # The token is derived from the server secret; after a restart with a new config, refetch once.
            if unsafe and response.status_code == 403 and attempt == 0 and "CSRF" in response.text:
                continue
            break
        if response.status_code >= 400:
            raise WebUIError(f"{method} {path} failed ({response.status_code}): {WebUIClient._detail(response)}")
        return response

    def get(self, path: str, **params) -> dict:
        return self.request("GET", path, params={k: v for k, v in params.items() if v not in (None, "")}).json()

    def post(self, path: str, body: dict | None = None) -> dict:
        return self.request("POST", path, json=body or {}).json()

    def csrf_token(self, refresh: bool = False) -> str:
        if self._csrf is None or refresh:
            session = self.request("GET", "/api/session").json()
            if session.get("auth_required") and not session.get("authenticated"):
                raise WebUIError("mflux-webui requires an API key; set MFLUX_WEB_API_KEY for the MCP server.")
            self._csrf = session["csrf"]
        return self._csrf

    @staticmethod
    def _detail(response: httpx.Response) -> str:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        return str(detail or response.text[:500] or response.reason_phrase)

    # ---------- server state ----------

    def settings(self) -> dict:
        if self._settings is None:
            self._settings = self.get("/api/settings")["runtime"]
        return self._settings

    def status(self) -> dict:
        return self.get("/api/status")

    def commands(self, refresh: bool = False) -> dict:
        if self._commands is None or refresh:
            self._commands = self.get("/api/commands")
        return self._commands

    def command_spec(self, command: str) -> dict:
        specs = {spec["command"]: spec for spec in self.commands()["commands"]}
        if command not in specs:
            raise WebUIError(f"Unknown command {command!r}; available: {', '.join(specs)}")
        return specs[command]

    def image_path(self, name: str) -> Path:
        return Path(self.settings()["output_dir"]) / name

    # ---------- inputs ----------

    def resolve_model(self, command: str, value: str | None) -> dict | None:
        if not value:
            return None
        commands = self.commands()
        for local in commands["local_models"]:
            if value in (local["name"], local["path"]) or value.casefold() == local["name"].casefold():
                return {"source": "local", "value": local["path"]}
        builtin = [model["name"] for model in self.command_spec(command)["models"]]
        if value in builtin:
            return {"source": "builtin", "value": value}
        if Path(value).expanduser().is_absolute():
            return {"source": "local", "value": str(Path(value).expanduser())}
        if value.count("/") == 1:
            return {"source": "hf", "value": value}
        local_names = [local["name"] for local in commands["local_models"]]
        raise WebUIError(
            f"Unknown model {value!r} for {command}. Local: {', '.join(local_names) or 'none'}; "
            f"built-in: {', '.join(builtin)}; or a HuggingFace repo like org/name."
        )

    def resolve_lora(self, value: str) -> str:
        for lora in self.commands()["local_loras"]:
            if value in (lora["name"], lora["path"]):
                return lora["path"]
        matches = [
            lora["path"] for lora in self.commands()["local_loras"] if value.casefold() in lora["name"].casefold()
        ]
        if len(matches) == 1:
            return matches[0]
        return value

    def upload(self, image: str) -> str:
        """Upload a local file or a gallery image as a web UI input and return its upload id."""
        path = Path(image).expanduser()
        if path.is_file():
            data, name = path.read_bytes(), path.name
        elif "/" not in image and image.lower().endswith(".png"):
            data, name = self.request("GET", f"/api/images/{image}").content, image
        else:
            raise WebUIError(f"Image not found: {image!r} is neither a local file nor a gallery image name")
        response = self.request("POST", "/api/uploads", files={"file": (name, data, "application/octet-stream")})
        return response.json()["id"]

    @staticmethod
    def normalize_options(options: dict | None) -> dict:
        normalized = {}
        for key, value in (options or {}).items():
            flag = key if key.startswith("--") else "--" + key.replace("_", "-")
            if flag in STRUCTURED_FLAGS:
                raise WebUIError(f"Pass {flag} with the {STRUCTURED_FLAGS[flag]!r} parameter, not in options")
            normalized[flag] = value
        return normalized

    # ---------- generation ----------

    def build_payload(
        self,
        command: str,
        prompt: str | None,
        options: dict | None = None,
        model: str | None = None,
        seeds: list[int] | None = None,
        loras: list[dict] | None = None,
        init_image: str | None = None,
        init_strength: float | None = None,
        references: list[str] | None = None,
        image_inputs: dict[str, str] | None = None,
        base: dict | None = None,
    ) -> dict:
        """A /api/generate payload; `base` (a gallery image's saved payload) supplies anything not given."""
        payload = copy.deepcopy(base) if base else {"command": command, "options": {}}
        payload["command"] = command
        payload["source"] = SOURCE
        payload["preview_every"] = 0
        payload.setdefault("options", {}).update(WebUIClient.normalize_options(options))
        if prompt is not None:
            payload["options"]["--prompt"] = prompt
        if model is not None:
            payload["model"] = self.resolve_model(command, model)
        if seeds is not None:
            payload["seeds"] = [int(seed) for seed in seeds]
        if loras is not None:
            payload["loras"] = [
                {"path": self.resolve_lora(str(entry["path"])), "scale": entry.get("scale", 1.0)} for entry in loras
            ]
        if init_image is not None:
            payload["image"] = {"upload": self.upload(init_image)}
        if init_strength is not None:
            payload.setdefault("image", None)
            if not payload["image"]:
                raise WebUIError("init_strength needs an init_image")
            payload["image"]["strength"] = init_strength
        if references is not None:
            payload["references"] = [self.upload(image) for image in references]
        if image_inputs is not None:
            payload["image_inputs"] = {
                (flag if flag.startswith("--") else "--" + flag.replace("_", "-")): self.upload(image)
                for flag, image in image_inputs.items()
            }
        return payload

    def submit(self, payload: dict) -> dict:
        return self.post("/api/generate", payload)

    def job(self, job_id: str) -> dict:
        return self.get(f"/api/jobs/{job_id}")

    def wait(self, job_id: str, timeout: float, on_event: Callable[[dict], None] | None = None) -> dict:
        """Follow the job's event stream until it finishes or `timeout` seconds pass; returns its snapshot."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                with self.http.stream(
                    "GET", f"/api/jobs/{job_id}/events", timeout=httpx.Timeout(30, read=60)
                ) as stream:
                    if stream.status_code >= 400:
                        stream.read()
                        raise WebUIError(f"Job {job_id}: {WebUIClient._detail(stream)}")
                    for line in stream.iter_lines():
                        if line.startswith("data: ") and on_event is not None:
                            on_event(json.loads(line[6:]))
                        if time.monotonic() >= deadline:
                            break
            except httpx.TransportError:
                # Long gaps (model loading) can outlast the read timeout; the snapshot below decides.
                time.sleep(1)
            snapshot = self.job(job_id)
            if snapshot["status"] in ("done", "error", "cancelled"):
                return snapshot
        return self.job(job_id)

    def cancel(self, job_id: str) -> dict:
        return self.post(f"/api/jobs/{job_id}/cancel")

    # ---------- gallery ----------

    def gallery(self, limit: int = 20, offset: int = 0, query: str | None = None, command: str | None = None,
                source: str | None = None) -> dict:  # fmt: skip
        return self.get("/api/gallery", limit=limit, offset=offset, q=query, command=command, source=source)

    def image_metadata(self, name: str) -> dict:
        return self.get(f"/api/images/{name}/metadata")

    def image_bytes(self, name: str) -> bytes:
        path = self.image_path(name)
        if path.is_file():
            return path.read_bytes()
        return self.request("GET", f"/api/images/{name}").content
