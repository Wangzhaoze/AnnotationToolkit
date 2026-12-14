"""Heavy assets (model weights): listed in assets/manifest.json, stored in a private Hugging Face bucket.

Every asset has a ``path`` (relative to the assets folder and to the bucket), a ``group``, its ``size`` and
``sha256``. Downloads go to ``<file>.part`` and are renamed only after the sha256 matches, so a file under
its final name is always complete. Transfers use the ``hf`` command line tool.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .env import ROOT, assets_root, setting
from .hashing import matches, sha256_file

MANIFEST = ROOT / 'assets' / 'manifest.json'
BUCKET_PREFIX = 'hf://buckets/'
DEFAULT_GROUPS = 'lidar'


class AssetError(Exception):
    """A problem the user has to fix (printed without a traceback)."""


# ------------------------------------------------------------------ manifest
def load_manifest(path: Path = MANIFEST) -> dict:
    if not path.is_file():
        raise AssetError(f'{path} not found')
    data = json.loads(path.read_text(encoding='utf-8'))
    seen = set()
    for asset in data.get('assets', []):
        for key in ('path', 'group', 'size', 'sha256'):
            if key not in asset:
                raise AssetError(f'manifest entry {asset} has no {key}')
        if asset['path'] in seen:
            raise AssetError(f'{asset["path"]} is listed twice in the manifest')
        if Path(asset['path']).is_absolute() or '..' in Path(asset['path']).parts:
            raise AssetError(f'{asset["path"]}: paths in the manifest must stay inside the assets folder')
        seen.add(asset['path'])
    return data


def save_manifest(data: dict, path: Path = MANIFEST) -> None:
    data['assets'] = sorted(data.get('assets', []), key=lambda a: (a['group'], a['path']))
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def bucket_uri(manifest: dict) -> str:
    """hf://buckets/<namespace>/<name> from ATK_ASSET_BUCKET or the manifest."""
    value = (setting('ATK_ASSET_BUCKET') or manifest.get('bucket') or '').strip().rstrip('/')
    if value and not value.startswith(BUCKET_PREFIX):
        value = BUCKET_PREFIX + value
    if not value or '<' in value or value.count('/') != 4:
        raise AssetError('No asset bucket set: put "bucket": "hf://buckets/<user>/AnnotationToolkit_Assets" in '
                         'assets/manifest.json or ATK_ASSET_BUCKET=<user>/AnnotationToolkit_Assets in .env')
    return value


def groups(manifest: dict) -> list[str]:
    return sorted({a['group'] for a in manifest['assets']})


def select(manifest: dict, wanted_groups=(), wanted_paths=(), default_all: bool = False) -> list[dict]:
    """Assets of the given groups and paths. With neither: all assets (default_all) or ATK_ASSET_GROUPS."""
    assets = manifest['assets']
    wanted_groups = [g for item in wanted_groups for g in item.split(',') if g]
    if not wanted_groups and not wanted_paths:
        if default_all:
            return list(assets)
        wanted_groups = [g.strip() for g in (setting('ATK_ASSET_GROUPS') or DEFAULT_GROUPS).split(',') if g.strip()]
    if 'all' in wanted_groups:
        return list(assets)
    known = set(groups(manifest))
    unknown = [g for g in wanted_groups if g not in known]
    if unknown:
        raise AssetError(f'unknown group(s): {", ".join(unknown)} (known: {", ".join(sorted(known))}, all)')
    by_path = {a['path']: a for a in assets}
    missing = [p for p in wanted_paths if p.replace('\\', '/') not in by_path]
    if missing:
        raise AssetError(f'not in the manifest: {", ".join(missing)}')
    chosen = {p.replace('\\', '/') for p in wanted_paths}
    return [a for a in assets if a['group'] in wanted_groups or a['path'] in chosen]


def local_path(asset: dict, root: Path | None = None) -> Path:
    return (root or assets_root()) / asset['path']


def state(asset: dict, root: Path | None = None) -> str:
    """'ok' (present with the right size; the hash is checked by verify), 'missing' or 'wrong size'."""
    path = local_path(asset, root)
    if not path.is_file():
        return 'missing'
    return 'ok' if path.stat().st_size == asset['size'] else 'wrong size'


def human(size: float) -> str:
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if size < 1024 or unit == 'TB':
            return f'{size:.0f} {unit}' if unit == 'B' else f'{size:.1f} {unit}'
        size /= 1024


# ----------------------------------------------------------------- transport
class Transport:
    """Calls the ``hf`` command line tool. Tests replace it with a fake."""

    def __init__(self):
        self.exe = shutil.which('hf')

    def _hf(self, *args: str, capture: bool = False) -> subprocess.CompletedProcess:
        if not self.exe:
            raise AssetError('The Hugging Face CLI "hf" is not installed: pip install -U "huggingface_hub[cli]"')
        return subprocess.run([self.exe, *args], text=True, capture_output=capture)

    def bucket_download(self, uri: str, dest: Path) -> bool:
        return self._hf('buckets', 'cp', uri, str(dest)).returncode == 0

    def bucket_upload(self, src: Path, uri: str) -> bool:
        return self._hf('buckets', 'cp', str(src), uri).returncode == 0

    def bucket_files(self, bucket: str) -> dict[str, int]:
        """{path: size} of every file in the bucket ({} for an empty bucket)."""
        result = self._hf('buckets', 'list', bucket[len(BUCKET_PREFIX):], '-R', '--json', capture=True)
        if result.returncode != 0:
            raise AssetError(f'cannot list {bucket}: {(result.stderr or result.stdout).strip()[:500]}')
        text = result.stdout.strip()
        entries = json.loads(text) if text else []
        if isinstance(entries, dict):
            entries = entries.get('files') or entries.get('items') or []
        files = {}
        for e in entries:
            if e.get('type') in ('directory', 'folder', 'dir'):
                continue
            name = e.get('path') or e.get('name')
            if name:
                files[name.lstrip('/')] = int(e.get('size') or 0)
        return files

    def repo_download(self, repo: str, file: str, revision: str | None, local_dir: Path) -> Path | None:
        args = ['download', repo, file, '--local-dir', str(local_dir)]
        if revision:
            args += ['--revision', revision]
        return local_dir / file if self._hf(*args).returncode == 0 else None


# ------------------------------------------------------------------ commands
def _check(path: Path, asset: dict) -> str | None:
    """None when ``path`` is the asset, else what is wrong."""
    if not path.is_file():
        return 'not downloaded'
    if path.stat().st_size != asset['size']:
        return f'size {path.stat().st_size} != {asset["size"]}'
    ok, digest = matches(path, asset['sha256'])
    return None if ok else f'sha256 {digest[:12]}… != {asset["sha256"][:12]}…'


def status(manifest: dict, root: Path | None = None, out=print) -> int:
    root = root or assets_root()
    out(f'Assets in {root}')
    width = max(len(a['path']) for a in manifest['assets'])
    total = {'ok': 0, 'missing': 0, 'wrong size': 0}
    for a in manifest['assets']:
        s = state(a, root); total[s] += 1
        out(f'  {"✓" if s == "ok" else "✗"} {a["path"]:<{width}}  {a["group"]:<10} {human(a["size"]):>9}  {s}')
    out(f'{total["ok"]} ready, {total["missing"]} missing, {total["wrong size"]} with a wrong size '
        f'(sizes only; "assets verify" checks the sha256)')
    return 0


def pull(manifest: dict, selected: list[dict], transport: Transport, root: Path | None = None, out=print) -> int:
    root = root or assets_root(); failed = []
    todo = [a for a in selected if state(a, root) != 'ok']
    out(f'{len(selected) - len(todo)} of {len(selected)} already present; downloading {len(todo)} '
        f'({human(sum(a["size"] for a in todo))})')
    try:
        bucket = bucket_uri(manifest) if todo else None
    except AssetError:
        if not all(a.get('fallback') for a in todo):
            raise
        bucket = None; out('No asset bucket set; using the upstream sources')
    for a in todo:
        dest = local_path(a, root); dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + '.part')
        problem = 'no asset bucket set'
        if bucket:
            part.unlink(missing_ok=True)
            out(f'↓ {a["path"]} from the bucket')
            problem = _check(part, a) if transport.bucket_download(f'{bucket}/{a["path"]}', part) else 'download failed'
        if problem and a.get('fallback', {}).get('type') == 'hf':
            fb = a['fallback']; out(f'  {problem}; trying {fb["repo"]}')
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.download_') as tmp:
                got = transport.repo_download(fb['repo'], fb['file'], fb.get('revision'), Path(tmp))
                problem = _check(got, a) if got else 'download failed'
                if not problem:
                    os.replace(got, part)
        if problem:
            part.unlink(missing_ok=True); failed.append(f'{a["path"]}: {problem}'); out(f'  ✗ {problem}')
            continue
        os.replace(part, dest); out(f'  ✓ {human(a["size"])}, sha256 ok')
    for line in failed:
        out(f'FAILED {line}')
    return 1 if failed else 0


def verify(manifest: dict, selected: list[dict], root: Path | None = None, out=print) -> int:
    root = root or assets_root(); bad = 0; missing = 0
    for a in selected:
        path = local_path(a, root)
        if not path.is_file():
            missing += 1; continue
        problem = _check(path, a)
        out(f'  {"✓" if not problem else "✗"} {a["path"]}' + (f'  {problem}' if problem else ''))
        bad += bool(problem)
    out(f'{len(selected) - bad - missing} ok, {bad} bad, {missing} not downloaded')
    return 1 if bad else 0


def add(manifest: dict, file: Path, group: str, path: str | None = None, origin: str = '', license: str = '',
        root: Path | None = None, out=print) -> dict:
    """Register ``file`` as an asset (copied into the assets folder unless it is already there)."""
    root = root or assets_root()
    if not file.is_file():
        raise AssetError(f'{file} is not a file')
    rel = (path or f'checkpoints/{group}/{file.name}').replace('\\', '/')
    if Path(rel).is_absolute() or '..' in Path(rel).parts:
        raise AssetError(f'{rel}: give a path inside the assets folder, e.g. checkpoints/{group}/{file.name}')
    digest = sha256_file(file)
    entry = dict(path=rel, group=group, size=file.stat().st_size, sha256=digest, origin=origin, license=license)
    old = next((a for a in manifest['assets'] if a['path'] == rel), None)
    if old and old['sha256'] != digest:
        raise AssetError(f'{rel} is already a different file; register the new weights under a new name (e.g. _v2) '
                         'so that older manifests still find theirs')
    dest = root / rel
    if dest.resolve() != file.resolve():
        if dest.exists() and _check(dest, entry):
            raise AssetError(f'{dest} exists and is a different file')
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + '.part'); shutil.copy2(file, part)
            if _check(part, entry):
                part.unlink(); raise AssetError(f'copying {file} to {dest} did not produce the same file; try again')
            os.replace(part, dest)
    if old:
        old.update({k: v for k, v in entry.items() if v or k not in old}); out(f'{rel}: already registered')
    else:
        manifest['assets'].append(entry); out(f'{rel}: registered ({human(entry["size"])}, group {group})')
    return entry


def adopt(manifest: dict, source: Path, copy: bool = False, root: Path | None = None, out=print) -> int:
    """Move (or copy) files under ``source`` that are manifest assets into the assets folder."""
    root = root or assets_root()
    if not source.is_dir():
        raise AssetError(f'{source} is not a folder')
    by_size: dict[int, list[dict]] = {}
    for a in manifest['assets']:
        by_size.setdefault(a['size'], []).append(a)
    unknown = []; done = 0
    for file in sorted(p for p in source.rglob('*') if p.is_file()):
        candidates = by_size.get(file.stat().st_size, [])
        digest = sha256_file(file) if candidates else None
        asset = next((a for a in candidates if a['sha256'] == digest), None)
        if asset is None and candidates:  # a hash error on an unstable machine must not lose a match
            digest = sha256_file(file); asset = next((a for a in candidates if a['sha256'] == digest), None)
        if asset is None:
            unknown.append(file); continue
        dest = local_path(asset, root)
        if dest.resolve() == file.resolve():
            continue
        if dest.exists() and not _check(dest, asset):
            out(f'= {asset["path"]} already present')
            if not copy:
                file.unlink(); out(f'  removed the duplicate {file}')
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + '.part'); shutil.copy2(file, part)
        problem = _check(part, asset)
        if problem:
            part.unlink(); out(f'✗ {asset["path"]}: copy is not identical ({problem}); source kept'); continue
        os.replace(part, dest); done += 1
        if not copy:
            file.unlink()
        out(f'{"copied" if copy else "moved"} {file} -> {asset["path"]}')
    for file in unknown:
        out(f'? {file}: not in the manifest (register it with "assets add")')
    out(f'{done} file(s) {"copied" if copy else "moved"}, {len(unknown)} unknown')
    return 0


def push(manifest: dict, selected: list[dict], transport: Transport, yes: bool = False, root: Path | None = None,
         out=print, ask=input) -> int:
    root = root or assets_root(); bucket = bucket_uri(manifest)
    remote = transport.bucket_files(bucket)
    plan, problems = [], []
    for a in selected:
        if a['path'] in remote:
            if remote[a['path']] != a['size']:
                problems.append(f'{a["path"]}: the bucket has a different file ({remote[a["path"]]} bytes) under this name')
            continue
        problem = _check(local_path(a, root), a)
        (problems.append(f'{a["path"]}: {problem}') if problem else plan.append(a))
    for line in problems:
        out(f'✗ {line}')
    if not plan:
        out(f'Nothing to upload to {bucket}.'); return 1 if problems else 0
    out(f'Upload to {bucket}:')
    for a in plan:
        out(f'  {a["path"]}  {human(a["size"])}')
    out(f'  total {human(sum(a["size"] for a in plan))}')
    if not yes:
        if not sys.stdin.isatty():
            raise AssetError('confirm with --yes (no terminal to ask)')
        if ask('Upload? [y/N] ').strip().lower() not in ('y', 'yes'):
            out('Cancelled.'); return 1
    failed = []
    for a in plan:
        out(f'↑ {a["path"]}')
        if not transport.bucket_upload(local_path(a, root), f'{bucket}/{a["path"]}'):
            failed.append(a['path'])
    remote = transport.bucket_files(bucket)
    failed += [a['path'] for a in plan if a['path'] not in failed and remote.get(a['path']) != a['size']]
    for path in failed:
        out(f'FAILED {path}')
    out(f'{len(plan) - len(failed)} uploaded, {len(failed)} failed')
    return 1 if failed or problems else 0
