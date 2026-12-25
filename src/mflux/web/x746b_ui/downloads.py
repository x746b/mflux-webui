import os
import urllib.request


class DownloadsDisabled(RuntimeError): ...


class DownloadPolicy:
    HINT = (
        "Downloads are disabled (--no-downloads) and this job needs files that are not on this Mac. "
        "Choose Weights → Local folder, or restart mflux-webui without --no-downloads."
    )
    disabled = False

    @staticmethod
    def disable() -> None:
        """Keep this process, and anything it starts, from fetching weights."""
        from huggingface_hub import constants

        os.environ["HF_HUB_OFFLINE"] = "1"
        # huggingface_hub reads the variable once, on import, which may already have happened.
        constants.HF_HUB_OFFLINE = True
        # Depth Pro's weights come from a plain URL, which the Hub's offline mode does not cover.
        urllib.request.urlretrieve = DownloadPolicy._refuse
        DownloadPolicy.disabled = True

    @staticmethod
    def _refuse(url, *args, **kwargs):
        raise DownloadsDisabled(f"Not downloading {url}")

    @staticmethod
    def blocked(exc: BaseException | None) -> bool:
        # Upstream wraps some download failures, so look through the causes as well.
        from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled

        seen = set()
        while DownloadPolicy.disabled and exc is not None and id(exc) not in seen:
            if isinstance(exc, (DownloadsDisabled, LocalEntryNotFoundError, OfflineModeIsEnabled)):
                return True
            seen.add(id(exc))
            exc = exc.__cause__ or exc.__context__
        return False
