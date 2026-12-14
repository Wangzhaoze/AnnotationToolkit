"""python tools/atk.py <command> — set up, build, run and manage the assets of AnnotationToolkit."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import assets as A
from . import check as C
from . import docker as D
from . import doctor as Doc
from .env import ENV_FILE, write_env


def _assets(args) -> int:
    manifest = A.load_manifest()
    cmd = args.assets_cmd
    if cmd == 'status':
        return A.status(manifest)
    if cmd == 'pull':
        return A.pull(manifest, A.select(manifest, args.group, args.paths), A.Transport())
    if cmd == 'verify':
        return A.verify(manifest, A.select(manifest, args.group, args.paths, default_all=True))
    if cmd == 'push':
        return A.push(manifest, A.select(manifest, args.group, args.paths, default_all=True), A.Transport(), yes=args.yes)
    if cmd == 'adopt':
        return A.adopt(manifest, Path(args.folder), copy=args.copy)
    if cmd == 'add':
        A.add(manifest, Path(args.file), args.group, args.path, args.origin, args.license)
        A.save_manifest(manifest)
        print('assets/manifest.json updated; upload with: python tools/atk.py assets push')
        return 0
    raise AssertionError(cmd)


INIT_KEYS = (('projects_root', 'RADELFT_ANNOTATION_ROOT', 'annotation project folder (mounted at /annotation-v1)'),
             ('dataset_root', 'RADELFT_DATASET_ROOT', 'RaDelft dataset folder'),
             ('calibration_root', 'RADELFT_CALIBRATION_ROOT', 'calibration folder (default: the one in the repository)'),
             ('rorad_root', 'RORAD_DATASET_ROOT', 'RoRad dataset folder'),
             ('assets_root', 'ATK_ASSETS_ROOT', 'where model weights are downloaded (default ./assets)'),
             ('groups', 'ATK_ASSET_GROUPS', 'asset groups to pull by default, e.g. lidar,camera'),
             ('bucket', 'ATK_ASSET_BUCKET', 'Hugging Face bucket with the weights, <user>/AnnotationToolkit_Assets'),
             ('worker_deps', 'ATK_WORKER_DEPS', 'worker dependency layer: docker-image://<image>, or service:worker-deps to build it'))


def _init(args) -> int:
    existed = ENV_FILE.is_file()
    values = {key: getattr(args, name) for name, key, _ in INIT_KEYS if getattr(args, name) is not None}
    values = {k: v.replace('\\', '/') for k, v in values.items()}
    done = write_env(values)
    print(f'{"Updated" if existed else "Created"} {ENV_FILE}' + (f': {", ".join(done)}' if done else ''))
    print('Next: python tools/atk.py doctor')
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='python tools/atk.py', description=__doc__.split(' — ')[1])
    sub = p.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('doctor', help='check that this machine can build and run AnnotationToolkit')
    c.add_argument('--gpu', action='store_true', help='also start a container to test GPU access (after build)')
    c = sub.add_parser('init', help='create or update .env (local paths and settings; never committed)')
    for name, key, text in INIT_KEYS:
        c.add_argument('--' + name.replace('_', '-'), dest=name, help=f'{text} [{key}]')
    c = sub.add_parser('build', help='docker compose build (worker dependency layer first), with retries')
    c.add_argument('services', nargs='*'); c.add_argument('--no-cache', action='store_true')
    c.add_argument('--local-deps', action='store_true',
                   help='build the worker dependency layer from source (about an hour) instead of using the prebuilt one')
    c.add_argument('--retries', type=int, default=None,
                   help='retry a failed build this many times (default ATK_BUILD_RETRIES, else 0); finished steps are cached')
    c = sub.add_parser('up', help='start the services and print the addresses'); c.add_argument('services', nargs='*')
    c = sub.add_parser('down', help='stop the services')
    c = sub.add_parser('logs', help='follow the service logs'); c.add_argument('services', nargs='*')
    c = sub.add_parser('check', help='refuse large files, weights, build outputs and secrets in git (pre-commit)')
    c.add_argument('--staged', action='store_true', help='only files staged for the next commit')

    a = sub.add_parser('assets', help='model weights: status, pull, verify, push, add, adopt')
    asub = a.add_subparsers(dest='assets_cmd', required=True)
    asub.add_parser('status', help='which assets are present (by size)')
    for name, text in (('pull', 'download missing assets (default groups: ATK_ASSET_GROUPS in .env, else lidar)'),
                       ('verify', 'check the sha256 of local assets (default: all)'),
                       ('push', 'upload assets that the bucket does not have yet (default: all)')):
        c = asub.add_parser(name, help=text)
        c.add_argument('--group', '-g', action='append', default=[], help='group (repeatable, comma separated, or "all")')
        c.add_argument('paths', nargs='*', help='asset paths as in assets/manifest.json')
        if name == 'push':
            c.add_argument('--yes', '-y', action='store_true', help='upload without asking')
    c = asub.add_parser('add', help='register a new asset in the manifest (copies it into the assets folder)')
    c.add_argument('file'); c.add_argument('--group', '-g', required=True)
    c.add_argument('--path', help='path inside the assets folder (default checkpoints/<group>/<file name>)')
    c.add_argument('--origin', default='', help='where it comes from'); c.add_argument('--license', default='')
    c = asub.add_parser('adopt', help='move local copies of manifest assets into the assets folder (matched by sha256)')
    c.add_argument('folder'); c.add_argument('--copy', action='store_true', help='copy instead of move')
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
        except (AttributeError, ValueError):
            pass
    args = parser().parse_args(argv)
    try:
        if args.cmd == 'assets':
            return _assets(args)
        if args.cmd == 'doctor':
            return Doc.run(args.gpu)
        if args.cmd == 'init':
            return _init(args)
        if args.cmd == 'build':
            return D.build(args.services, args.no_cache, args.local_deps, retries=args.retries)
        if args.cmd == 'up':
            return D.up(args.services)
        if args.cmd == 'down':
            return D.compose('down')
        if args.cmd == 'logs':
            return D.compose('logs', '-f', '--tail', '100', *args.services)
        if args.cmd == 'check':
            return C.run(args.staged)
    except A.AssetError as error:
        print(f'error: {error}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('interrupted', file=sys.stderr)
        return 130
    raise AssertionError(args.cmd)
