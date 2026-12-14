#!/usr/bin/env python3
"""One-off: remove model weights, compiled files and vendored media from the WHOLE git history.

    python tools/purge_history.py                 # dry run: what would be removed, how big the history is
    python tools/purge_history.py --apply         # mirror backup first, then rewrite this clone

Rewriting history changes every commit hash. Afterwards push with
    git push --force --all origin && git push --force --tags origin
and everybody re-clones. Needs git-filter-repo (pip install git-filter-repo).
The script never pushes.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Removed from every commit. Weights are assets (assets/manifest.json), *.so are compiled by the Docker build,
# the WildDet3D folders are demos, docs, sample media and notebooks that our vendored version does not keep.
GLOBS = ['*.so', '*.pyd', '*.pt', '*.pth', '*.ckpt', '*.safetensors', '*.onnx', '*.ipynb', '*.pdf', '*.gif', '*.mp4']
PATHS = ['services/workers/base/ckpts/', 'storage/']
for base in ('services/workers/base/WildDet3D/', 'services/workers/base/vendor/WildDet3D/'):
    PATHS += [base + p for p in ('demo/', 'docs/', 'third_party/sam3/assets/', 'third_party/sam3/examples/',
                                 'third_party/sam3/scripts/eval/silver/fathomnet_image_uuids.json',
                                 'third_party/sam3/scripts/eval/silver/inaturalist_image_subset.json', 'third_party/lingbot_depth/assets/',
                                 'third_party/lingbot_depth/examples/', 'output.png', '1776075514918495264.png')]


def git(*args: str, cwd: Path = ROOT, capture: bool = True) -> str:
    r = subprocess.run(['git', *args], cwd=cwd, capture_output=capture, text=True)
    if r.returncode != 0:
        raise SystemExit(f'git {" ".join(args)} failed:\n{(r.stderr or "").strip()}')
    return (r.stdout or '').strip()


def pack_size(cwd: Path = ROOT) -> str:
    stats = dict(line.split(': ', 1) for line in git('count-objects', '-vH', cwd=cwd).splitlines())
    return stats.get('size-pack', '?')


def matched(path: str) -> bool:
    name = path.rsplit('/', 1)[-1]
    return any(path.startswith(p) if p.endswith('/') else path == p for p in PATHS) or \
        any(re.fullmatch(g.replace('.', r'\.').replace('*', '.*'), name) for g in GLOBS)


def blobs() -> list[tuple[int, str]]:
    out = subprocess.run('git rev-list --objects --all | git cat-file --batch-check="%(objecttype) %(objectsize) %(rest)"',
                         cwd=ROOT, shell=True, capture_output=True, text=True, check=True).stdout
    found = {}
    for line in out.splitlines():
        kind, size, *rest = line.split(' ', 2)
        if kind == 'blob' and rest:
            found[rest[0]] = max(found.get(rest[0], 0), int(size))
    return sorted(((s, p) for p, s in found.items()), reverse=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--apply', action='store_true', help='back up and rewrite (default: dry run)')
    ap.add_argument('--backup', help='mirror backup path (default: next to the repository, <name>-mirror-<UTC>.git)')
    args = ap.parse_args(argv)

    all_blobs = blobs()
    removed = [(s, p) for s, p in all_blobs if matched(p)]
    print(f'History now: pack {pack_size()}, {len(all_blobs)} paths. Removing {len(removed)} paths '
          f'({sum(s for s, _ in removed) / 1048576:.0f} MB of their largest versions), e.g.:')
    for size, path in removed[:12]:
        print(f'  {size / 1048576:7.1f} MB  {path}')
    tracked = [p for p in git('ls-files').splitlines() if matched(p)]
    if tracked:
        print('These files are still in the current tree and would disappear from it:\n  ' + '\n  '.join(tracked))
        return 2
    kept = [(s, p) for s, p in all_blobs if not matched(p)][:5]
    print('Largest paths that stay: ' + ', '.join(f'{p} ({s / 1048576:.1f} MB)' for s, p in kept))
    if not args.apply:
        print('Dry run. Run with --apply to back up and rewrite.')
        return 0

    if git('status', '--porcelain'):
        print('Commit or stash your changes first (the working tree is not clean).'); return 2
    if subprocess.run(['git', 'filter-repo', '--version'], cwd=ROOT, capture_output=True).returncode != 0:
        print('git-filter-repo is not installed: pip install git-filter-repo'); return 2
    remotes = {name: git('remote', 'get-url', name) for name in git('remote').split()}
    backup = Path(args.backup) if args.backup else ROOT.parent / f'{ROOT.name}-mirror-{datetime.now(timezone.utc):%Y-%m-%d_%H-%M-%S}.git'
    if backup.exists():
        print(f'{backup} exists; choose another --backup'); return 2
    print(f'Backup: git clone --mirror -> {backup}')
    git('clone', '--mirror', str(ROOT), str(backup))
    commits = git('rev-list', '--all', '--count')
    if git('rev-list', '--all', '--count', cwd=backup) != commits:
        print('The backup does not have every commit; stopping.'); return 2

    cmd = ['git', 'filter-repo', '--force', '--invert-paths']
    for p in PATHS:
        cmd += ['--path', p]
    for g in GLOBS:
        cmd += ['--path-glob', g, '--path-glob', f'**/{g}']
    print('Rewriting ...', flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        print(f'git filter-repo failed; the backup is in {backup}'); return 1
    for name, url in remotes.items():  # filter-repo removes remotes so that nothing is pushed by accident
        if name not in git('remote').split():
            git('remote', 'add', name, url)
    git('reflog', 'expire', '--expire=now', '--all')
    git('gc', '--prune=now', '--aggressive', capture=False)
    left = [(s, p) for s, p in blobs() if matched(p)]
    print(f'Done: pack {pack_size()}, {git("rev-list", "--all", "--count")} commits (before: {commits}); '
          f'{len(left)} matching paths left. Backup: {backup}')
    print('Check it, then push: git push --force --all origin && git push --force --tags origin')
    return 1 if left else 0


if __name__ == '__main__':
    sys.exit(main())
