# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""A file a build downloads once and pins by content: a published head, a calibration split."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import urllib.request


def fetch_pinned(url: str, path: Path, digest: str, *, tag: str, remedy: str) -> Path:
    """`path`, downloaded from `url` once, refused unless its sha256 is `digest`.

    A file fetched over the network decides what the device graph computes, and a truncated or
    substituted file can still look well formed. The digest is verified on a cached file too,
    so a cache corrupted after the download is caught rather than reused for every build after
    it. `tag` labels the download line; `remedy` is the caller's other way out of a refusal.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"[{tag}] downloading {url} -> {path}")
        # Fetch beside the cache entry and rename, so an interrupted download cannot leave a
        # truncated file at the path every later build reads. The pid keeps two builds racing
        # on the shared cache off each other's temporary.
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        try:
            urllib.request.urlretrieve(url, part)
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        raise ValueError(
            f"{path} is not the file this recipe is pinned to: its sha256 is {actual}, and "
            f"{url} is pinned to {digest}. Delete the file so the build fetches it again, or "
            f"{remedy}."
        )
    return path
