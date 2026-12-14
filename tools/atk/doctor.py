"""`atk doctor`: is this machine ready to build and run AnnotationToolkit? Every failed check says how to fix it."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from . import assets as A
from .docker import DEPS_IMAGE, PREBUILT_DEPS, image_label
from .env import ENV_FILE, ROOT, assets_root, read_env, setting


def _run(*cmd: str, timeout: int = 60) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return 127, str(error)


def checks(gpu_test: bool = False):
    """Yields (status, what, fix) with status 'ok', 'warn' or 'fail'."""
    yield ('ok' if sys.version_info >= (3, 10) else 'fail', f'Python {sys.version.split()[0]}', 'install Python 3.10 or newer')
    code, out = _run('git', 'config', '--get', 'core.hooksPath')
    yield ('ok' if out == '.githooks' else 'warn', 'git pre-commit check enabled', 'git config core.hooksPath .githooks')

    if not shutil.which('docker'):
        yield ('fail', 'Docker', 'install Docker Desktop (Windows/macOS) or Docker Engine + NVIDIA Container Toolkit (Linux)')
    else:
        code, out = _run('docker', 'info', '--format', '{{.ServerVersion}}')
        yield ('ok' if code == 0 else 'fail', f'Docker daemon {out if code == 0 else ""}'.strip(), 'start Docker Desktop / the docker service')
        code, out = _run('docker', 'compose', 'version', '--short')
        yield ('ok' if code == 0 else 'fail', f'Docker Compose {out if code == 0 else ""}'.strip(), 'install the docker compose plugin (v2)')
    code, out = _run('nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader')
    yield ('ok' if code == 0 else 'fail', 'NVIDIA GPU: ' + (out.splitlines()[0] if code == 0 and out else 'not found'),
           'install the NVIDIA driver (the worker needs a CUDA GPU)')
    if gpu_test:
        image = next((i for i in (DEPS_IMAGE, PREBUILT_DEPS) if image_label(i, 'none') is not None), None)
        if image is None:
            yield ('warn', 'GPU inside Docker: not tested (build first)', 'python tools/atk.py build, then doctor --gpu')
        else:
            code, out = _run('docker', 'run', '--rm', '--gpus', 'all', image, 'nvidia-smi', '-L', timeout=180)
            yield ('ok' if code == 0 else 'fail', 'GPU inside Docker', 'enable GPU support in Docker (WSL2 backend / NVIDIA Container Toolkit)')

    if not shutil.which('hf'):
        yield ('fail', 'Hugging Face CLI (hf)', 'pip install -U "huggingface_hub[cli]"')
    else:
        code, out = _run('hf', 'auth', 'whoami')
        yield ('ok' if code == 0 else 'fail', 'Hugging Face login' + (f': {out.splitlines()[0]}' if code == 0 and out else ''),
               'hf auth login (a token with read access to the asset bucket)')

    if not ENV_FILE.is_file():
        yield ('fail', '.env', 'python tools/atk.py init --projects-root <annotation project> --dataset-root <dataset>')
    else:
        env = read_env()
        for key in ('RADELFT_ANNOTATION_ROOT', 'RADELFT_DATASET_ROOT', 'RADELFT_CALIBRATION_ROOT'):
            value = env.get(key)
            if value:
                path = Path(value) if Path(value).is_absolute() else ROOT / value
                yield ('ok' if path.is_dir() else 'warn', f'{key} = {value}' + ('' if path.is_dir() else ' (missing)'),
                       f'create it or fix {key} in .env')

    try:
        manifest = A.load_manifest()
        wanted = A.select(manifest)
        missing = [a for a in wanted if A.state(a) != 'ok']
        groups = setting('ATK_ASSET_GROUPS') or A.DEFAULT_GROUPS
        yield ('ok' if not missing else 'fail', f'assets ({groups}): {len(wanted) - len(missing)}/{len(wanted)} present in {assets_root()}',
               'python tools/atk.py assets pull')
        need = sum(a['size'] for a in missing)
        if need:
            folder = assets_root()
            while not folder.exists():
                folder = folder.parent
            free = shutil.disk_usage(folder).free
            yield ('ok' if free > need * 1.2 else 'fail', f'disk space for assets: {A.human(free)} free, {A.human(need)} needed',
                   'free disk space or set ATK_ASSETS_ROOT in .env to another drive')
        try:
            A.bucket_uri(manifest); yield ('ok', 'asset bucket configured', '')
        except A.AssetError:
            yield ('warn', 'asset bucket not configured', 'set ATK_ASSET_BUCKET=<user>/AnnotationToolkit_Assets in .env')
    except A.AssetError as error:
        yield ('fail', f'assets/manifest.json: {error}', 'restore assets/manifest.json from git')


def run(gpu_test: bool = False, out=print) -> int:
    failed = 0
    for status, what, fix in checks(gpu_test):
        mark = {'ok': '✓', 'warn': '!', 'fail': '✗'}[status]
        out(f' {mark} {what}' + (f'\n     → {fix}' if status != 'ok' and fix else ''))
        failed += status == 'fail'
    out('Ready.' if not failed else f'{failed} problem(s) to fix.')
    return 1 if failed else 0
