"""Resumable HTTPS downloads that only succeed if size and SHA-256 are right."""

from __future__ import annotations

import hashlib
import http.client
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .. import __version__
from ..errors import DownloadError, ModelVerificationError
from ..export.encoder import require_space

log = logging.getLogger(__name__)
BLOCK = 1 << 18
NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, OSError)


def sha256_file(path: Path, checkpoint: Callable[[], None] = lambda: None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            checkpoint()
            digest.update(block)
    return digest.hexdigest()


def download(urls: tuple[str, ...], target: Path, size: int, sha256: str,
             progress: Callable[[int], None] = lambda _bytes: None,
             checkpoint: Callable[[], None] = lambda: None, attempts: int = 3) -> None:
    """Fetch ``target`` from the first URL that works.

    Data goes to ``<target>.part``, which is kept when interrupted so that the next call
    resumes. ``checkpoint`` may raise to cancel.
    """
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    require_space(target.parent, size - have + 50 * 2 ** 20, "the download")
    failures = []
    for url in urls:
        for attempt in range(attempts):
            checkpoint()
            try:
                _fetch(url, part, size, progress, checkpoint)
            except NETWORK_ERRORS as exc:
                log.warning("Download of %s failed (attempt %d): %s", url, attempt + 1, exc)
                failures.append(f"{url}: {exc}")
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404, 410):
                    break
                continue
            if part.stat().st_size != size:
                failures.append(f"{url}: got {part.stat().st_size} of {size} bytes")
                continue
            if sha256_file(part, checkpoint) == sha256:
                os.replace(part, target)
                return
            part.unlink()
            failures.append(f"{url}: SHA-256 mismatch")
            log.error("Checksum mismatch for %s", url)
    detail = "\n".join(failures)
    if failures and "SHA-256" in failures[-1]:
        raise ModelVerificationError(
            f"{target.name} did not match its expected checksum and was deleted. Nothing was "
            "installed. Try again later.", detail)
    raise DownloadError(
        f"{target.name} could not be downloaded. Check the internet connection and try again; "
        "the download will continue where it stopped.", detail)


def _fetch(url: str, part: Path, size: int, progress, checkpoint) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have == size:
        progress(have)
        return
    request = urllib.request.Request(url, headers={"User-Agent": f"CleanFrameAI/{__version__}"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=30) as response:
        if have and response.status != 206:  # the server ignored the range
            have = 0
        with open(part, "ab" if have else "wb") as out:
            progress(have)
            while block := response.read(BLOCK):
                checkpoint()
                have += len(block)
                if have > size:
                    out.close()
                    part.unlink()
                    raise OSError("server sent more data than expected")
                out.write(block)
                progress(have)
