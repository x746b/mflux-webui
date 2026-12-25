"""--no-downloads and the --models-dir startup check."""

import sys
import urllib.request

import pytest
from huggingface_hub import constants, hf_hub_download, snapshot_download

from mflux.web.x746b_ui import cli
from mflux.web.x746b_ui.downloads import DownloadPolicy
from tests.web.test_runner import FakeAdapter, FakeInvocation, runner, wait  # noqa: F401

pytestmark = pytest.mark.fast


@pytest.fixture
def no_downloads(monkeypatch):
    # Registered first so that everything disable() changes is restored.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(urllib.request, "urlretrieve", urllib.request.urlretrieve)
    monkeypatch.setattr(DownloadPolicy, "disabled", False)
    DownloadPolicy.disable()


@pytest.mark.parametrize(
    "fetch",
    [
        lambda path: snapshot_download("example/none", cache_dir=path),
        lambda path: hf_hub_download("example/none", "model.safetensors", cache_dir=path),
        lambda path: urllib.request.urlretrieve("https://example.invalid/depth.pt", path / "depth.pt"),
    ],
)
def test_blocked_downloads_end_the_job_with_a_hint(no_downloads, runner, tmp_path, fetch):  # noqa: F811
    class Downloading(FakeAdapter):
        def load(self, args):
            try:
                fetch(tmp_path)
            except Exception as exc:
                raise RuntimeError("wrapped by the core") from exc

    job = wait(runner.submit(FakeInvocation(Downloading(), tmp_path), {}))
    assert job.status == "error"
    assert job.error == DownloadPolicy.HINT


def test_other_errors_keep_their_message(no_downloads):
    assert not DownloadPolicy.blocked(ValueError("bad"))


def test_missing_models_dir_stops_startup(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["mflux-webui", "--models-dir", str(tmp_path / "gone")])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2
    assert "not an existing directory" in capsys.readouterr().err
