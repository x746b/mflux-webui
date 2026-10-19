import asyncio
import json
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("mcp")

from mflux.web.x746b_ui.auth import WebAuth  # noqa: E402
from mflux.web.x746b_ui.mcp_server import WebUIMCP  # noqa: E402
from mflux.web.x746b_ui.runner import Job  # noqa: E402
from mflux.web.x746b_ui.webui_client import WebUIClient, WebUIError  # noqa: E402
from tests.web.test_app import KEY, client_for, csrf, make_app, png_bytes  # noqa: E402
from tests.web.test_runner import FakeAdapter, FakeInvocation  # noqa: E402

pytestmark = pytest.mark.fast


def write_image(out, stem, prompt, command="mflux-generate-qwen-2.1", source=None, seed=3):
    (out / f"{stem}.png").write_bytes(png_bytes())
    (out / f"{stem}.metadata.json").write_text(json.dumps({"prompt": prompt, "seed": seed}))
    payload = {"command": command, "options": {"--prompt": prompt, "--steps": 4}, "seeds": []}
    if source:
        payload["source"] = source
    (out / f"{stem}.web.json").write_text(json.dumps({"command": command, "payload": payload, "seed": seed}))


def call(mcp, tool, **arguments):
    result = asyncio.run(mcp.server.call_tool(tool, arguments))
    assert not result.is_error, result.content[0].text
    return result


def test_gallery_filters_by_prompt_command_and_source(tmp_path):
    web = make_app(tmp_path)
    out = web.settings.output_dir
    write_image(out, "a", "A red Teapot")
    write_image(out, "b", "a blue teapot", command="mflux-generate-z-image-turbo", source="mcp")
    write_image(out, "c", "a mountain lake", source="mcp")
    client = client_for(web)
    names = lambda **params: [i["name"] for i in client.get("/api/gallery", params=params).json()["items"]]  # noqa: E731
    assert sorted(names(q="teapot")) == ["a.png", "b.png"]
    assert names(q="TEAPOT", source="mcp") == ["b.png"]
    assert names(command="mflux-generate-z-image-turbo") == ["b.png"]
    assert sorted(names(source="web")) == ["a.png"]
    listing = client.get("/api/gallery", params={"source": "mcp", "limit": 1}).json()
    assert listing["total"] == 2 and len(listing["items"]) == 1


def test_generate_rejects_malformed_source(tmp_path):
    client = client_for(make_app(tmp_path))
    body = {"command": "mflux-generate-qwen-2.1", "options": {"--prompt": "x"}, "source": "Agent Smith!"}
    response = client.post("/api/generate", json=body, headers=csrf(client))
    assert response.status_code == 400 and "source" in response.json()["detail"]


def test_job_snapshot_reports_source(tmp_path):
    invocation = FakeInvocation(FakeAdapter(), tmp_path)
    assert Job(invocation=invocation, payload={"source": "mcp"}).snapshot()["source"] == "mcp"
    assert Job(invocation=invocation, payload={}).snapshot()["source"] == "web"


def test_client_fetches_csrf_and_uploads_files_and_gallery_images(tmp_path):
    web = make_app(tmp_path)
    write_image(web.settings.output_dir, "a", "teapot")
    local = tmp_path / "layer.png"
    local.write_bytes(png_bytes((10, 200, 10)))
    client = WebUIClient(http=client_for(web))
    from_file, from_gallery = client.upload(str(local)), client.upload("a.png")
    assert from_file != from_gallery
    assert web.guard.upload_file(from_file).is_file() and web.guard.upload_file(from_gallery).is_file()
    with pytest.raises(WebUIError, match="neither a local file nor a gallery image"):
        client.upload("missing/thing.png")
    with pytest.raises(WebUIError, match="404"):
        client.upload("missing.png")


def test_client_needs_api_key_when_server_requires_one(tmp_path):
    web = make_app(tmp_path, api_key_hash=WebAuth.hash_key(KEY))
    with pytest.raises(WebUIError, match="401"):
        WebUIClient(http=client_for(web)).settings()
    http = client_for(web)
    http.headers["Authorization"] = f"Bearer {KEY}"
    assert WebUIClient(http=http).settings()["output_dir"] == str(web.settings.output_dir)


def test_client_builds_payloads_like_the_browser(tmp_path):
    client = WebUIClient(http=client_for(make_app(tmp_path)))
    payload = client.build_payload(
        "mflux-generate-qwen-2.1", "teapot", {"steps": 8, "negative_prompt": "blur"}, model="qwen-image-2.1", seeds=[5]
    )
    assert payload["options"] == {"--steps": 8, "--negative-prompt": "blur", "--prompt": "teapot"}
    assert payload["model"] == {"source": "builtin", "value": "qwen-image-2.1"}
    assert payload["seeds"] == [5] and payload["source"] == "mcp"
    assert client.resolve_model("mflux-generate-qwen-2.1", "org/model") == {"source": "hf", "value": "org/model"}
    with pytest.raises(WebUIError, match="Unknown model"):
        client.resolve_model("mflux-generate-qwen-2.1", "nonsense")
    with pytest.raises(WebUIError, match="'seeds' parameter"):
        client.build_payload("mflux-generate-qwen-2.1", "x", {"--seed": 1})
    with pytest.raises(WebUIError, match="needs an init_image"):
        client.build_payload("mflux-generate-qwen-2.1", "x", init_strength=0.5)

    base = {"command": "mflux-generate-qwen-2.1", "options": {"--prompt": "old", "--steps": 4}, "seeds": [9]}
    remixed = client.build_payload("mflux-generate-qwen-2.1", None, {"--steps": 30}, base=base)
    assert remixed["options"] == {"--prompt": "old", "--steps": 30} and remixed["seeds"] == [9]
    assert base["options"]["--steps"] == 4


def test_mcp_lists_tools_and_reads_the_gallery(tmp_path):
    web = make_app(tmp_path)
    write_image(web.settings.output_dir, "a", "teapot", seed=11)
    mcp = WebUIMCP(WebUIClient(http=client_for(web)))
    tools = {tool.name: tool for tool in asyncio.run(mcp.server.list_tools())}
    assert {"generate", "remix", "list_gallery", "get_image", "get_job", "cancel_job"} <= set(tools)
    assert "ctx" not in tools["generate"].input_schema["properties"]

    listing = json.loads(call(mcp, "list_gallery").content[0].text)
    assert listing["items"][0]["path"] == str(web.settings.output_dir / "a.png")
    image = call(mcp, "get_image", name="a.png", max_size=8)
    assert [content.type for content in image.content] == ["text", "image"]
    assert json.loads(image.content[0].text)["web"]["seed"] == 11


def test_mcp_generate_and_remix_follow_the_job_to_its_images(tmp_path, monkeypatch):
    web = make_app(tmp_path)
    out = web.settings.output_dir
    write_image(out, "preview", "teapot", seed=11)
    submitted = []

    def submit(invocation, payload, preview_every=0):
        submitted.append(payload)
        job = Job(invocation=FakeInvocation(FakeAdapter(), out), payload=payload)
        job.emit("progress", seed=1, step=1, total=1)
        job.images, job.status, job.started_at, job.finished_at = ["preview.png"], "done", time.time(), time.time()
        web.runner._jobs[job.id] = job
        return job

    monkeypatch.setattr(web.runner, "submit", submit)
    mcp = WebUIMCP(WebUIClient(http=client_for(web)))

    result = call(mcp, "generate", command="mflux-generate-qwen-2.1", prompt="a teapot", options={"steps": 2})
    job = json.loads(result.content[0].text)
    assert job["status"] == "done" and job["source"] == "mcp"
    assert job["images"] == [{"name": "preview.png", "path": str(out / "preview.png")}]
    assert result.content[1].type == "image"
    assert submitted[-1]["options"] == {"--steps": 2, "--prompt": "a teapot"}

    call(mcp, "remix", name="preview.png", options={"--steps": 20}, thumbnail=False)
    assert submitted[-1]["options"] == {"--prompt": "teapot", "--steps": 20}
    assert submitted[-1]["seeds"] == [11] and submitted[-1]["source"] == "mcp"
