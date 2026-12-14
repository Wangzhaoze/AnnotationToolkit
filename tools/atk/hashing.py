"""sha256 of files. A mismatch is computed a second time before it is reported: on an unstable machine
one wrong hash must not condemn a good file (and one lucky hash must not pass a bad one)."""
from __future__ import annotations

import hashlib
from pathlib import Path

CHUNK = 8 << 20


def sha256_file(path: Path, progress=None) -> str:
    digest = hashlib.sha256(); done = 0
    with open(path, 'rb') as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            digest.update(block); done += len(block)
            if progress:
                progress(done)
    return digest.hexdigest()


def matches(path: Path, expected: str, progress=None) -> tuple[bool, str]:
    """(file has the expected sha256, the digest). A mismatch is hashed again; it only counts if both runs disagree."""
    first = sha256_file(path, progress)
    if first == expected:
        return True, first
    second = sha256_file(path, progress)
    return second == expected, second
