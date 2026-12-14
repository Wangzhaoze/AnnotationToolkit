"""Building and running the Docker services."""
from __future__ import annotations

import hashlib
import os
import re
import socket
import subprocess

from .env import ROOT, setting

DEPS_DOCKERFILE = ROOT / 'docker' / 'worker-deps' / 'Dockerfile'
DEPS_TAG = 'annotationtoolkit-worker-deps:cu12.8-py3.11'
DEPS_LABEL = 'atk.deps-hash'
PROXY_VARS = ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'NO_PROXY', 'no_proxy')
PORTS = (('Studio (scene)', 3400), ('Studio (editing)', 3401), ('API', 8000))


def docker(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(['docker', *args], cwd=ROOT, text=True, capture_output=capture)


def compose(*args: str) -> int:
    return docker('compose', *args).returncode


def deps_inputs() -> list:
    """The deps Dockerfile and every file it COPYs (their content decides whether the image is current)."""
    text = DEPS_DOCKERFILE.read_text(encoding='utf-8')
    copies = re.findall(r'^COPY\s+(\S+)\s+\S+\s*$', text, flags=re.M)
    return [DEPS_DOCKERFILE] + [ROOT / c for c in copies]


COMMENT = re.compile(rb'^[ \t]*#(?![ \t]*(?:syntax|escape|check)[ \t]*=).*\n?', re.M)


def deps_hash() -> str:
    """Hash of the deps Dockerfile (comments ignored, parser directives kept) and the files it COPYs."""
    digest = hashlib.sha256()
    for path in deps_inputs():
        data = path.read_bytes().replace(b'\r\n', b'\n')
        if path == DEPS_DOCKERFILE:
            data = COMMENT.sub(b'', data)
        digest.update(path.relative_to(ROOT).as_posix().encode() + b'\0' + data + b'\0')
    return digest.hexdigest()[:16]


def image_label(image: str, label: str) -> str | None:
    """The label's value; '' when the image has no such label; None when the image does not exist."""
    result = docker('image', 'inspect', '--format', f'{{{{ index .Config.Labels "{label}" }}}}', image, capture=True)
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return '' if value in ('', '<no value>') else value


def build_args() -> list[str]:
    args = []
    for name in PROXY_VARS:
        if os.environ.get(name):
            args += ['--build-arg', f'{name}={os.environ[name]}']
    return args


def ensure_deps(rebuild: bool = False, out=print) -> int:
    """Make sure the worker dependency image exists: a prebuilt one (ATK_WORKER_DEPS_IMAGE) or a local build."""
    prebuilt = setting('ATK_WORKER_DEPS_IMAGE')
    if prebuilt:
        if image_label(prebuilt, DEPS_LABEL) is None:
            out(f'Pulling the prebuilt dependency image {prebuilt} ...')
            return docker('pull', prebuilt).returncode
        out(f'Dependency image: {prebuilt} (prebuilt, ATK_WORKER_DEPS_IMAGE)')
        return 0
    want = deps_hash(); have = image_label(DEPS_TAG, DEPS_LABEL)
    if have == want and not rebuild:
        out(f'Dependency image {DEPS_TAG} is up to date')
        return 0
    reason = 'not built yet' if have is None else 'rebuild requested' if rebuild and have == want else 'its inputs changed'
    out(f'Building {DEPS_TAG} ({reason}). The first build compiles Python and CUDA packages and can take an hour.')
    return docker('build', '-f', str(DEPS_DOCKERFILE.relative_to(ROOT)), '-t', DEPS_TAG, '--label', f'{DEPS_LABEL}={want}',
                  *build_args(), '.').returncode


def build(services: list[str], no_cache: bool = False, rebuild_deps: bool = False, out=print) -> int:
    if not services or 'worker-base' in services:
        code = ensure_deps(rebuild_deps, out)
        if code:
            return code
    return compose('build', *(['--no-cache'] if no_cache else []), *services)


def lan_addresses() -> list[str]:
    found = []
    try:  # the address used for outgoing traffic (no packet is sent)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('10.255.255.255', 1)); found.append(s.getsockname()[0]); s.close()
    except OSError:
        pass
    try:
        found += [a for a in socket.gethostbyname_ex(socket.gethostname())[2] if not a.startswith('127.')]
    except OSError:
        pass
    return list(dict.fromkeys(a for a in found if a and not a.startswith(('127.', '169.254.'))))


def up(services: list[str], out=print) -> int:
    code = compose('up', '-d', *services)
    if code == 0:
        hosts = ['localhost'] + lan_addresses()
        for name, port in PORTS:
            out(f'  {name:<17} ' + '   '.join(f'http://{h}:{port}' for h in hosts))
        out('  Open the project folder in the Studio at /annotation-v1')
    return code
