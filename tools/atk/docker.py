"""Building and running the Docker services."""
from __future__ import annotations

import os
import socket
import subprocess

from .env import ROOT, setting

DEPS_IMAGE = 'annotationtoolkit-worker-deps:cu12.8-py3.11'  # the worker-deps service in docker-compose.yml
# The same layer prebuilt on Docker Hub from docker/worker-deps/Dockerfile: the worker's default base.
PREBUILT_DEPS = 'wangzhaoze/radar-annotation-toolkit-worker-base-deps:cu12.8-cudnn-devel-ubuntu22.04-py3.11'
PROXY_VARS = ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'NO_PROXY', 'no_proxy')
PORTS = (('Studio (scene)', 3400), ('Studio (editing)', 3401), ('API', 8000))


def docker(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(['docker', *args], cwd=ROOT, text=True, capture_output=capture)


def compose(*args: str) -> int:
    return docker('compose', *args).returncode


def image_label(image: str, label: str) -> str | None:
    """The label's value; '' when the image has no such label; None when the image does not exist."""
    result = docker('image', 'inspect', '--format', f'{{{{ index .Config.Labels "{label}" }}}}', image, capture=True)
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return '' if value in ('', '<no value>') else value


def retrying(step, retries: int, out=print) -> int:
    """Run step() until it succeeds, at most retries + 1 times. Finished build steps are cached, so a retry
    repeats only the step that failed (for machines where compilers crash at random, e.g. unstable CPUs)."""
    for attempt in range(retries + 1):
        code = step()
        if code == 0 or attempt == retries:
            return code
        out(f'Build failed (exit {code}); retry {attempt + 1} of {retries}, finished steps are cached ...')
    return code


def build_retries(value: int | None = None) -> int:
    return value if value is not None else int(setting('ATK_BUILD_RETRIES', '0') or 0)


def build(services: list[str], no_cache: bool = False, local_deps: bool = False, out=print,
          retries: int | None = None) -> int:
    """docker compose build, retried on failure. The worker is built on the prebuilt dependency layer unless
    local_deps (or ATK_WORKER_DEPS=service:worker-deps): then compose builds worker-deps from source first."""
    retries = build_retries(retries)
    if local_deps:
        os.environ['ATK_WORKER_DEPS'] = 'service:worker-deps'
    profile = ['--profile', 'deps'] if setting('ATK_WORKER_DEPS', '').startswith('service:') else []
    first = [True]

    def step() -> int:  # --no-cache only on the first attempt, otherwise a retry would start from scratch
        args = ['--no-cache'] if no_cache and first[0] else []
        first[0] = False
        return compose(*profile, 'build', *args, *services)
    return retrying(step, retries, out)


def compose_services() -> list[str]:
    result = docker('compose', 'config', '--services', capture=True)
    return result.stdout.split() if result.returncode == 0 else []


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
