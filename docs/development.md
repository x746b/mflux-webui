# Development

[← README](../README.md)

For maintainer context, see the [handover history](history_log.md).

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

## Packaging and compatibility

The distribution owns only `mflux.web.x746b_ui`. It does not ship `mflux/__init__.py`, `mflux/web/__init__.py`, or any core model code. `mflux` supplies the inference implementation, while this package declares its web dependencies directly. Templates, JavaScript, CSS, and the favicon are included in the wheel.

The `mflux-webui` command is distinct from other packages' `mflux-web` commands. Existing output directories, `MFLUX_WEB_*` server settings, OpenAI/oMLX variables, and browser preferences remain compatible with the original UI. The default output directory stays `~/AI/mflux-web/outputs`.

Qwen geometry and prompt caches are trimmed by the UI after generation; upstream model files are not patched. The adapters depend on mflux APIs that can change, so every core dependency update needs automated checks and real generation testing.

The dependency is `mflux>=0.25.0,<0.26.0` from PyPI, which needs Pillow 13. The lockfile uses the registry release, and wheel installations carry the same version bounds without a source override. Startup checks the installed core's release series and required files and reports an actionable error for incompatible installations.

See [core compatibility and release checks](compatibility.md) for the tested baseline, package boundaries, and validation details.
