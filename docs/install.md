# Install and run

[← README](../README.md)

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

## Run

```bash
mflux-webui --models-dir ~/AI/models/diffusers --lora-dir ~/AI/models/diffusers/_LoRAs_ --output-dir ~/AI/mflux-web/outputs --max-memory-gb 110 --cache-size 0
```

Then open http://127.0.0.1:8001.

Adjust the paths and memory budget to suit your machine. The example uses `--cache-size 0` to unload weights after each run; omit it to keep a model cached for repeated generations.

`--models-dir` is the folder where you keep downloaded checkpoints. Each subfolder shows up under Weights → Local folder. The server does not start if the folder is missing. Add `--no-downloads` to use only files already on this Mac: a job that needs anything else stops with an error instead of fetching it. Generated images land in `--output-dir`, each with a small JSON file holding its settings; that is what the gallery reads.
