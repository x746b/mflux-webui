# Repository instructions

## Start here

Read [history_log.md](history_log.md) for the handover, then
[README.md](../../README.md), [architecture](../architecture.md), and
[compatibility](../compatibility.md) as needed. Keep the handover current when
making material changes; distinguish historical results from checks just run.

## Environment and dependencies

- Work in a checkout under `/tmp`; do not modify an installed tool environment to
  implement source changes. Stop services before deleting their working directory.
- Never install packages into system Python. Do not use `pip`, `pip3`,
  `uv pip install --system`, `--break-system-packages`, or sudo package installs.
- Use the project `.venv` through `uv sync`, or create an isolated environment with
  `uv venv` and explicitly target its interpreter with
  `uv pip install --python /absolute/path/to/.venv/bin/python3 ...`.
- Reuse appropriate environments. Do not install optional tools or download model
  weights or browsers unless the task calls for them. Do not run paid API checks
  without authorization.
- Keep credentials out of source, logs, test artifacts, and handovers. Document
  environment variable names, never values.

## Implementation boundaries

- Distribution: `mflux-webui-uno`; executable: `mflux-webui`; Python namespace:
  `mflux.web.x746b_ui`. Preserve existing config/output paths and `MFLUX_WEB_*`
  settings when changing packaging.
- Own only the UI namespace; do not ship parent namespace initializers or patch
  installed mflux model code. Core compatibility is bounded in `pyproject.toml`.
- Preserve serialized generation, precision-aware model caching, and the lock
  around CLI parsing that temporarily changes `sys.argv`.
- Keep path validation, authentication, CSRF checks, body/queue limits, and
  server-owned metadata options intact. New parser options need an explicit
  review before being exposed in forms or requests.
- Test behavior affected by a change. Browser smoke tests mock chat and do not
  establish live provider or real-model compatibility.

## Validation and releases

See the handover for fresh-checkout commands. Use `uv.lock` without incidental
upgrades. Run relevant tests and lint before reporting a code change complete;
state checks skipped and why. Documentation-only edits normally need a diff and
whitespace review.

Commit and pull-request text must not include `Co-Authored-By`, `Signed-off-by`,
`Generated with`, or other attribution metadata. Publishing is separate from
building: publish only within the requested task scope. PyPI release files are
immutable; a runtime change intended for publication needs a new version. Do not
move or overwrite the existing `v0.2.2` tag.
