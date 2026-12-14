"""Repository check: only source code and small configuration may be committed (used by .githooks/pre-commit)."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .env import ROOT

MAX_BYTES = 5 * 1024 * 1024
WEIGHTS = {'.pt', '.pth', '.ckpt', '.safetensors', '.onnx', '.bin', '.h5', '.tflite', '.engine'}
COMPILED = {'.so', '.pyd', '.o', '.a', '.dll', '.dylib', '.exe', '.whl', '.egg'}
ARRAYS = {'.npz', '.npy'}
ALLOWED_ARRAYS = re.compile(r'services/datasets/[^/]+/calibration/')   # calibration inputs referenced by calibration.json
SECRET = re.compile(rb'\bhf_[A-Za-z0-9]{30,}\b|\bgh[pousr]_[A-Za-z0-9]{30,}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----')
LOCAL_ONLY = re.compile(r'^(local|storage|reports)/|(^|/)\.env(\.(?!example$)[^/]*)?$|^assets/(?!manifest\.json$|README\.md$)')


def _git(*args: str) -> list[str]:
    out = subprocess.run(['git', *args], cwd=ROOT, capture_output=True, check=True).stdout
    return [p.decode('utf-8', 'replace') for p in out.split(b'\0') if p]


def files(staged_only: bool = False) -> list[str]:
    """Files that are (or are about to be) committed."""
    staged = _git('diff', '--cached', '--name-only', '-z', '--diff-filter=ACMR')
    return sorted(set(staged)) if staged_only else sorted(set(_git('ls-files', '-z')) | set(staged))


def problems(paths: list[str], root: Path = ROOT) -> list[str]:
    found = []
    for rel in paths:
        path = root / rel
        if not path.is_file():
            continue  # deleted in the working tree
        suffix = path.suffix.lower(); size = path.stat().st_size
        if LOCAL_ONLY.search(rel):
            found.append(f'{rel}: local-only file (projects, runtime state, .env, downloaded assets)')
        elif suffix in WEIGHTS:
            found.append(f'{rel}: model weights belong in assets/ (python tools/atk.py assets add)')
        elif suffix in COMPILED:
            found.append(f'{rel}: build output; it is compiled by the Docker build')
        elif suffix in ARRAYS and not ALLOWED_ARRAYS.match(rel):
            found.append(f'{rel}: data array; keep data outside the repository or register it as an asset')
        elif size > MAX_BYTES:
            found.append(f'{rel}: {size / 1048576:.1f} MB is over the {MAX_BYTES // 1048576} MB limit for committed files')
        elif size < 2 * 1024 * 1024 and SECRET.search(path.read_bytes()):
            found.append(f'{rel}: contains something that looks like an access token or private key')
    return found


def run(staged_only: bool = False, out=print) -> int:
    paths = files(staged_only)
    found = problems(paths)
    for line in found:
        out(f'✗ {line}')
    out(f'{len(paths)} file(s) checked, {len(found)} problem(s)')
    return 1 if found else 0
