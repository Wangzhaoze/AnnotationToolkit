"""Repository paths and settings (environment variables first, then the repository's .env file)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / '.env'
ENV_EXAMPLE = ROOT / '.env.example'


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    """KEY=VALUE lines of a .env file; comments, blank lines and malformed lines are skipped."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        values[key.strip()] = value
    return values


def write_env(values: dict[str, str], path: Path = ENV_FILE, example: Path = ENV_EXAMPLE) -> list[str]:
    """Create .env from .env.example (or update an existing one) with ``values``; other lines stay as they are.
    Returns the keys that were set."""
    lines = (path if path.is_file() else example).read_text(encoding='utf-8').splitlines()
    pending = {k: v for k, v in values.items() if v is not None}
    done = []
    for i, line in enumerate(lines):
        key = line.split('=', 1)[0].strip()
        if '=' in line and not line.lstrip().startswith('#') and key in pending:
            lines[i] = f'{key}={pending.pop(key)}'; done.append(key)
    for key, value in pending.items():
        lines.append(f'{key}={value}'); done.append(key)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.replace(tmp, path)
    return done


def setting(name: str, default: str | None = None) -> str | None:
    if name in os.environ:  # set in the environment, even empty: it wins over .env
        return os.environ[name] or default
    return read_env().get(name) or default


def assets_root() -> Path:
    """Where assets are downloaded to (ATK_ASSETS_ROOT, default <repo>/assets)."""
    value = setting('ATK_ASSETS_ROOT')
    path = Path(value) if value else ROOT / 'assets'
    return path if path.is_absolute() else ROOT / path
