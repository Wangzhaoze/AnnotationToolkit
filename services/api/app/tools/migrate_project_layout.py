"""Convert an annotation project to folder layout 2 (see ``app/services/project_layout.py``).

    python -m app.tools.migrate_project_layout <project>            print the plan and the checks
    python -m app.tools.migrate_project_layout <project> --apply    convert

Understands the layout written by older versions of the toolkit
(``annotations/<sequence id>/{frames,tracking_runs,pipeline,studio}``, ``detection_runs/``,
``camera_review_runs/``, ``odometry/<scene>/lidar_tracking_v1/poses.npz``, ``ckpts/`` ...) and
flattened copies of it (``<sequence id>/`` and ``trk-*`` folders in the project root).

Old IDs become UTC-time names (``trk-20261128-172407`` -> ``2026-11-28_17-24-07_tracking``) and
every reference the program follows is rewritten (version parents, active / previous version,
pipeline state, camera review input, run IDs inside frames and the Studio history). Odometry
``poses.npz`` becomes ``odometry_<time>.csv`` (read back and compared). Tracking versions must
contain every frame of the scene, otherwise nothing is changed.

``--apply`` builds the new folders in ``.migration_<time>/`` first, then moves them into place,
renames ``ckpts`` to ``checkpoints``, moves caches, and finally moves every old item into
``_legacy_backup_<time>/``. Nothing is deleted.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.services.odometry_csv import read_odometry, write_odometry
from app.services.project_layout import (LAYOUT_VERSION, ProjectLayout, SceneLayout, check_name, read_json, stamp_from_iso, stamp_from_legacy,
                                         unique_id, utc_stamp, write_json)

LEGACY_RUN = re.compile(r'(trk|csv|det)-\d{8}-\d{6}')  # named by their UTC start time


def mtime_stamp(path: Path) -> str:
    return utc_stamp(datetime.fromtimestamp(path.stat().st_mtime, timezone.utc))


def mtime_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()


def ranges(values) -> str:
    values = sorted(values); out = []; start = prev = None
    for v in values:
        if start is None:
            start = prev = v
        elif v == prev + 1:
            prev = v
        else:
            out.append(f'{start}-{prev}' if prev != start else f'{start}'); start = prev = v
    if start is not None:
        out.append(f'{start}-{prev}' if prev != start else f'{start}')
    return ', '.join(out)


def covers(full: Path, part: Path) -> bool:
    """True when every file of ``part`` is in ``full`` with the same bytes, or is empty in ``part`` (an interrupted copy)."""
    for path in part.rglob('*'):
        if path.is_file():
            twin = full / path.relative_to(part)
            if not twin.is_file() or (path.stat().st_size and (path.stat().st_size != twin.stat().st_size or path.read_bytes() != twin.read_bytes())):
                return False
    return True


def frame_files(directory: Path) -> dict[int, Path]:
    return {int(p.stem): p for p in directory.glob('*.json') if p.stem.isdigit()} if directory.is_dir() else {}


@dataclass
class Sequence:
    sid: str
    folder: Path
    scene: str
    total: int
    manifest: dict
    base: str | None = None


@dataclass
class Version:
    legacy: str | None          # old ID (None for the base frames)
    source: Path                # old folder with frames/
    scene: str
    kind: str
    new: str = ''
    info: dict = field(default_factory=dict)
    frames: int = 0


class Migration:
    def __init__(self, root: Path, scene: str | None = None):
        self.root = root; self.layout = ProjectLayout(root); self.scene_override = scene
        self.sequences: list[Sequence] = []; self.versions: list[Version] = []
        self.ids: dict[str, str] = {}                     # old run / detection IDs -> new names
        self.copies: list[tuple[Path, Path, bool]] = []   # (source, target relative to the project, rewrite IDs)
        self.moves: list[tuple[Path, Path]] = []          # big folders moved as they are (checkpoints, caches)
        self.generated: list[str] = []
        self.odometry: list[tuple[str, Path, str]] = []   # (scene, poses.npz, stamp)
        self.legacy: list[Path] = []; self.untouched: list[str] = []
        self.errors: list[str] = []; self.notes: list[str] = []
        self.stamp = utc_stamp()

    # ------------------------------------------------------------ discover
    def scene_of(self, sid: str) -> Sequence | None:
        return next((s for s in self.sequences if s.sid == sid), None)

    def by_scene(self, name: str) -> Sequence | None:
        return next((s for s in self.sequences if s.scene == name), None)

    def single(self, what: str) -> Sequence | None:
        if self.scene_override:
            seq = self.by_scene(self.scene_override)
            if seq is None:
                self.errors.append(f'--scene {self.scene_override}: no such scene')
            return seq
        if len(self.sequences) == 1:
            return self.sequences[0]
        self.errors.append(f'{what}: cannot tell which scene it belongs to; pass --scene <name>')
        return None

    def discover(self) -> None:
        root = self.root
        folders = [p for p in sorted((root / 'annotations').iterdir()) if (p / 'manifest.json').is_file()] if (root / 'annotations').is_dir() else []
        folders += [p for p in sorted(root.iterdir()) if p.is_dir() and (p / 'manifest.json').is_file()]
        for folder in folders:
            manifest = read_json(folder / 'manifest.json', {})
            sid = manifest.get('sequence_id') or folder.name
            scene = check_name(manifest.get('sequence_name') or sid, 'scene')
            if self.by_scene(scene):
                scene = f'{scene}__{sid[:8]}'
            self.sequences.append(Sequence(sid, folder, scene, int(manifest.get('total_frames') or 0), manifest))
            if folder.parent == root:
                self.legacy.append(folder)
        if (root / 'annotations').is_dir():
            self.legacy.append(root / 'annotations')
        if not self.sequences:
            self.errors.append('No sequence folder (manifest.json) found'); return
        for seq in self.sequences:
            if seq.total <= 0:
                self.errors.append(f'{seq.folder.name}/manifest.json has no total_frames')
        # versions: the base frames, tracking_runs/ of a sequence, and run folders in the project root
        for seq in self.sequences:
            if frame_files(seq.folder / 'frames'):
                stamp = stamp_from_iso(seq.manifest.get('updated_at')) or mtime_stamp(seq.folder / 'manifest.json')
                v = Version(None, seq.folder, seq.scene, 'base', info=dict(method='legacy_frames', legacy_path=f'{seq.folder.name}/frames'))
                v.new = f'{stamp}_base'; seq.base = v.new; self.versions.append(v)
            for run in sorted((seq.folder / 'tracking_runs').iterdir()) if (seq.folder / 'tracking_runs').is_dir() else []:
                if run.is_dir():
                    self.versions.append(Version(run.name, run, seq.scene, '', info=read_json(run / 'run.json', {}) or {}))
        for run in sorted(root.iterdir()):
            if run.is_dir() and (run / 'run.json').is_file() and (run / 'frames').is_dir() and not (run / 'manifest.json').is_file():
                self.legacy.append(run)
                twin = next((v for v in self.versions if v.legacy == run.name), None)
                if twin is not None:
                    self.pick_copy(twin, run); continue
                seq = self.single(run.name)
                if seq:
                    self.versions.append(Version(run.name, run, seq.scene, '', info=read_json(run / 'run.json', {}) or {}))
        for v in self.versions:
            if v.legacy is not None:
                v.kind = self.kind(v); v.new = None
        # name versions (sorted by time so that suffixes for equal times are stable)
        taken: dict[str, set[str]] = {}
        for v in self.versions:
            if v.kind == 'base':
                taken.setdefault(v.scene, set()).add(v.new)
        for v in self.versions:
            if v.legacy is None:
                continue
            stamp = stamp_from_legacy(v.legacy) if LEGACY_RUN.fullmatch(v.legacy) else None
            stamp = stamp or stamp_from_iso((read_json(v.source / 'report.json', {}) or {}).get('created')) or mtime_stamp(v.source / 'run.json'
                                                                                                                      if (v.source / 'run.json').is_file() else v.source)
            names = taken.setdefault(v.scene, set())
            v.new = unique_id(f'{stamp}_{v.kind}', names.__contains__); names.add(v.new)
            if v.legacy in self.ids and self.ids[v.legacy] != v.new:
                self.errors.append(f'Version {v.legacy} exists twice')
            self.ids[v.legacy] = v.new
        self.discover_detections()
        self.discover_other()

    def pick_copy(self, v: Version, other: Path) -> None:
        """The same run copied twice (e.g. tracking_runs/<id> and a loose <id>/ in the root): use the copy that holds
        everything the other one has. A copy cut off during copying (missing or empty files) counts as covered."""
        here, there = v.source.relative_to(self.root).as_posix(), other.relative_to(self.root).as_posix()
        if covers(v.source, other):
            self.notes.append(f'{there}: same run as {here} (identical or an incomplete copy of it); {here} is used')
        elif covers(other, v.source):
            self.notes.append(f'{here}: same run as {there} (an incomplete copy of it); {there} is used')
            v.source = other; v.info = read_json(other / 'run.json', {}) or {}
        else:
            self.errors.append(f'Version {v.legacy} exists twice with different content: {here} and {there}; keep one of them')

    def kind(self, v: Version) -> str:
        method = v.info.get('method') or (v.info.get('config') or {}).get('method') or ''
        name = v.legacy or ''
        if method == 'studio_pipeline':
            return 'tracking'
        if method == 'csv_import' or name.startswith('csv-'):
            return 'csv-import'
        if method == 'annotation_studio' or name.endswith('_studio'):
            return 'edits'
        if method == 'camera_review' or name.endswith('_camera_review'):
            return 'camera-review'
        if name.startswith('trk-') and not method:
            return 'tracking'
        return 'lidar-tracking'

    def discover_detections(self) -> None:
        root = self.root; found: list[tuple[str, Path, Sequence]] = []
        if (root / 'detection_runs').is_dir():
            self.legacy.append(root / 'detection_runs')
            for scene_dir in sorted((root / 'detection_runs').iterdir()):
                seq = self.by_scene(scene_dir.name) if scene_dir.is_dir() else None
                if scene_dir.is_dir() and seq is None:
                    self.notes.append(f'detection_runs/{scene_dir.name}: no such scene in this project, left in the legacy backup')
                for run in sorted(scene_dir.iterdir()) if seq else []:
                    if run.is_dir():
                        found.append((run.name, run, seq))
        for run in sorted(root.iterdir()):
            if run.is_dir() and run.name.startswith('det-') and (run / 'raw').is_dir():
                seq = self.single(run.name)
                if seq:
                    found.append((run.name, run, seq))
                self.legacy.append(run)
        taken: dict[str, set[str]] = {}
        for name, run, seq in found:
            stamp = stamp_from_legacy(name) or mtime_stamp(run)
            names = taken.setdefault(seq.scene, set()); new = unique_id(stamp, names.__contains__); names.add(new)
            self.ids[name] = new
            self.copies.append((run, Path('scenes') / seq.scene / 'detections' / new, False))

    def discover_other(self) -> None:
        root = self.root
        for seq in self.sequences:
            scene = Path('scenes') / seq.scene; folder = seq.folder
            known = {'manifest.json', 'frames', 'tracking_runs', 'active_layer.json', 'previous_active_layer.json', 'detection_source.json',
                     'pipeline', 'studio', 'studio_archive', 'camera_semantic'}
            if (folder / 'pipeline' / 'state.json').is_file():
                self.copies.append((folder / 'pipeline' / 'state.json', scene / 'pipeline_state.json', True))
            if (folder / 'studio').is_dir():
                for item in sorted((folder / 'studio').iterdir()):
                    target = scene / 'history' / ('studio_history.sqlite' if item.name == 'history.sqlite' else item.name)
                    self.copies.append((item, target, True))
            if (folder / 'studio_archive').is_dir():
                for item in sorted((folder / 'studio_archive').iterdir()):
                    match = re.fullmatch(r'before_(.+)_(\d{8}-\d{6})', item.name)
                    name = f'{stamp_from_legacy(match.group(2))}_before_{self.ids.get(match.group(1), match.group(1))}' if match else item.name
                    for sub in sorted(item.iterdir()) if item.is_dir() else []:
                        self.copies.append((sub, scene / 'history' / 'archive' / name / ('studio_history.sqlite' if sub.name == 'history.sqlite' else sub.name), True))
            if (folder / 'camera_semantic').is_dir():
                self.copies.append((folder / 'camera_semantic', scene / 'camera_semantic', False))
            for item in sorted(folder.iterdir()):
                if item.name not in known:
                    self.notes.append(f'{folder.relative_to(root)}/{item.name}: not part of the new layout, kept in the legacy backup only')
            # camera review and camera inference runs of this sequence
            for old, new in (('camera_review_runs', 'camera_review'), ('camera_runs', 'camera_inference')):
                source = root / old / seq.sid
                if source.is_dir():
                    for item in sorted(source.iterdir()):
                        self.copies.append((item, scene / new / item.name, old == 'camera_review_runs'))
            # pipeline_runs/<scene>/<run>: older detection outputs (detection_source.json may point there)
            if (root / 'pipeline_runs' / seq.scene).is_dir():
                for item in sorted((root / 'pipeline_runs' / seq.scene).iterdir()):
                    self.copies.append((item, scene / 'detections' / item.name, False))
            # odometry/<scene>/: poses -> CSV, everything else -> odometry/reports/
            odo = root / 'odometry' / seq.scene
            poses = odo / 'lidar_tracking_v1' / 'poses.npz'
            loose = root / 'lidar_tracking_v1' / 'poses.npz'
            if not poses.is_file() and loose.is_file() and self.single('lidar_tracking_v1') is seq:
                poses = loose
            if poses.is_file():
                self.odometry.append((seq.scene, poses, mtime_stamp(poses)))
            elif seq.scene.startswith('Scene'):
                self.notes.append(f'{seq.scene}: no odometry poses.npz found; tracking needs scenes/{seq.scene}/odometry/odometry_<time>.csv')
            if odo.is_dir():
                for item in sorted(odo.iterdir()):
                    if item.name == 'lidar_tracking_v1' and item.is_dir():
                        for sub in sorted(item.iterdir()):
                            if sub.name != 'poses.npz':  # converted to odometry_<time>.csv
                                self.copies.append((sub, scene / 'odometry' / 'reports' / item.name / sub.name, False))
                    else:
                        self.copies.append((item, scene / 'odometry' / 'reports' / item.name, False))
        for name in ('camera_review_runs', 'camera_runs', 'pipeline_runs', 'odometry', 'lidar_tracking_v1', 'runtime_state', 'logs', 'backups'):
            if (root / name).exists():
                self.legacy.append(root / name)
        if (root / 'lidar_tracking_v1').is_dir() and (root / 'odometry').is_dir():
            twin = [(p, root / 'odometry' / s.scene / 'lidar_tracking_v1' / p.name) for s in self.sequences for p in (root / 'lidar_tracking_v1').iterdir()]
            if not all(b.is_file() and a.read_bytes() == b.read_bytes() for a, b in twin):
                self.notes.append('lidar_tracking_v1/ differs from odometry/<scene>/lidar_tracking_v1/: kept in the legacy backup, the odometry/ copy is used')
        # backups/<scene>_before_<run>_<time>.zip -> scenes/<scene>/backups/<time>_before_<version>.zip
        for item in sorted((root / 'backups').glob('*.zip')) if (root / 'backups').is_dir() else []:
            match = re.fullmatch(r'(.+?)_before_(.+)_(\d{8}-\d{6})\.zip', item.name)
            seq = self.by_scene(match.group(1)) if match else None
            if seq:
                self.copies.append((item, Path('scenes') / seq.scene / 'backups' / f'{stamp_from_legacy(match.group(3))}_before_{self.ids.get(match.group(2), match.group(2))}.zip', False))
            else:
                self.notes.append(f'backups/{item.name}: unknown scene, kept in the legacy backup only')
        # runtime state: current project pointer and job records
        for old in (root / 'runtime_state' / 'app_state', ):
            for item in sorted(old.rglob('*')) if old.is_dir() else []:
                if item.is_file():
                    self.copies.append((item, Path('runtime') / 'app_state' / item.relative_to(old), False))
        for old, new in ((root / 'cache' / 'jobs', 'jobs'), (root / 'logs', 'logs')):
            for item in sorted(old.rglob('*')) if old.is_dir() else []:
                if item.is_file():
                    self.copies.append((item, Path('runtime') / new / item.relative_to(old), False))
        # big folders: renamed, not copied
        if (root / 'ckpts').is_dir():
            if (root / 'checkpoints').exists() and any((root / 'checkpoints').iterdir()):
                listing = lambda d: {p.relative_to(d).as_posix(): p.stat().st_size for p in d.rglob('*') if p.is_file()}
                old, new = listing(root / 'ckpts'), listing(root / 'checkpoints')
                if all(new.get(k) == v for k, v in old.items()):
                    self.legacy.append(root / 'ckpts')  # a second copy of weights already in checkpoints/
                else:
                    self.errors.append('ckpts/ has weights that checkpoints/ does not; merge them into checkpoints/ by hand first')
            else:
                self.moves.append((root / 'ckpts', root / 'checkpoints'))
        for cache_scene in sorted((root / 'cache' / 'radelft').iterdir()) if (root / 'cache' / 'radelft').is_dir() else []:
            for old, new in (('points', 'points'), ('RAMaps', 'radar_maps')):
                if (cache_scene / old).is_dir():
                    self.moves.append((cache_scene / old, root / 'cache' / cache_scene.name / new))
        for name in ('radelft', 'studio', 'jobs'):
            if (root / 'cache' / name).exists():
                self.legacy.append(root / 'cache' / name)
        handled = {p.name for p in self.legacy} | {'project.json', 'calibration', 'ckpts', 'checkpoints', 'cache', 'runtime', 'scenes', 'README.md'}
        self.untouched = sorted(p.name for p in root.iterdir() if p.name not in handled and not p.name.startswith(('_legacy_backup_', '.migration_')))

    # -------------------------------------------------------------- checks
    def check(self) -> None:
        """Every frame JSON readable; full versions complete; references resolvable."""
        for v in self.versions:
            seq = self.by_scene(v.scene); files = frame_files(v.source / 'frames'); v.frames = len(files)
            bad = []
            for i, path in files.items():
                try:
                    json.loads(path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    bad.append(i)
            if bad:
                self.errors.append(f'{v.legacy or "base"}: unreadable frame JSON {ranges(bad)}')
            outside = [i for i in files if i >= seq.total]
            if outside:
                self.errors.append(f'{v.legacy or "base"}: frames beyond the scene ({ranges(outside)})')
            if v.kind in ('tracking', 'csv-import') and len(files) != seq.total:
                missing = sorted(set(range(seq.total)) - set(files))
                self.errors.append(f'{v.legacy} ({v.source.relative_to(self.root)}) has {len(files)}/{seq.total} frames; missing {ranges(missing)}. '
                                   'Copy the complete folder from the original machine first.')
        for seq in self.sequences:
            for name in ('active_layer.json', 'previous_active_layer.json'):
                run = (read_json(seq.folder / name, {}) or {}).get('run_id')
                if run and run not in self.ids:
                    (self.errors if name == 'active_layer.json' else self.notes).append(f'{seq.folder.name}/{name} points to {run}, which is not in this project')
        for scene, poses, stamp in self.odometry:
            with np.load(poses, allow_pickle=False) as data:
                T = data['T_map_from_lidar']; seq = self.by_scene(scene)
                if T.shape != (seq.total, 4, 4) or len(data['timestamps_ns']) != seq.total or not np.isfinite(T).all():
                    self.errors.append(f'{poses.relative_to(self.root)}: {T.shape[0]} poses for {seq.total} frames')

    # --------------------------------------------------------------- rewrite
    def remap(self, value):
        if isinstance(value, str):
            return self.ids.get(value, value)
        if isinstance(value, list):
            return [self.remap(v) for v in value]
        if isinstance(value, dict):
            return {k: self.remap(v) for k, v in value.items()}
        return value

    def rewrite_json_text(self, text: str) -> str:
        if not any(old in text for old in self.ids):
            return text
        value = self.remap(json.loads(text))
        return json.dumps(value, indent=2) if text.lstrip('{[ ').startswith('\n') or '\n  ' in text[:400] else json.dumps(value)

    def version_info(self, v: Version, seq: Sequence) -> dict:
        if v.kind == 'base':
            created = seq.manifest.get('updated_at')
            return dict(id=v.new, kind='base', status='complete', created=created, parent=None, legacy_id=None, **v.info)
        run = dict(v.info); run.pop('run_id', None)
        parent = run.pop('parent_layer', None); parent = run.pop('parent', parent)
        report = read_json(v.source / 'report.json', {}) or {}
        created = report.get('created') or run.get('published') or mtime_iso(v.source / 'run.json' if (v.source / 'run.json').is_file() else v.source)
        out = dict(id=v.new, kind=v.kind, status=run.pop('status', 'complete'), created=created,
                   parent=self.ids.get(parent, parent), legacy_id=v.legacy)
        if out['parent'] is None and v.frames < seq.total and seq.base:
            out['parent'] = seq.base  # an old sparse layer without parent showed the base frames below it
        if 'replaced_layer' in run:
            run['replaced'] = run.pop('replaced_layer')
        if v.kind == 'lidar-tracking':
            out['job_id'] = v.legacy  # a resumed tracking job finds its version by this
        out.update(self.remap(run))
        return out

    def scene_info(self, seq: Sequence) -> dict:
        active = (read_json(seq.folder / 'active_layer.json', {}) or {}).get('run_id')
        previous = (read_json(seq.folder / 'previous_active_layer.json', {}) or {}).get('run_id')
        source = read_json(seq.folder / 'detection_source.json', None)
        if source and str(source.get('path', '')).startswith('pipeline_runs/'):
            parts = Path(source['path']).parts  # pipeline_runs/<scene>/<run>/...
            moved = Path('scenes', seq.scene, 'detections', *parts[2:])
            if (self.root / source['path']).exists():
                source = dict(source, path=moved.as_posix(), legacy_path=source['path'])
            else:
                self.notes.append(f'{seq.scene}: detection source {source["path"]} is not in this project; the base version is used instead')
                source = None
        return dict(layout=LAYOUT_VERSION, scene=seq.scene, sequence_id=seq.sid, sequence_name=seq.manifest.get('sequence_name'),
                    class_names=seq.manifest.get('class_names'), total_frames=seq.total,
                    active_version=self.ids.get(active, active) if active else seq.base, previous_version=self.ids.get(previous) if previous else None,
                    base_version=seq.base, detection_source=source, migrated=dict(at=datetime.now(timezone.utc).isoformat(),
                                                                                  legacy_backup=f'_legacy_backup_{self.stamp}', ids=self.ids))

    # ------------------------------------------------------------------ plan
    def print_plan(self) -> None:
        rel = lambda p: p.relative_to(self.root).as_posix() if p.is_relative_to(self.root) else str(p)
        print(f'Project: {self.root}\n')
        for seq in self.sequences:
            print(f'Scene {seq.scene}: sequence {seq.sid}, {seq.total} frames, from {rel(seq.folder)}')
        print('\nVersions (old -> scenes/<scene>/versions/<new>):')
        for v in sorted(self.versions, key=lambda v: v.new):
            print(f'  {(v.legacy or rel(v.source) + "/frames"):<40} -> {v.scene}/versions/{v.new}  ({v.kind}, {v.frames} frames)')
        if [k for k in self.ids if k.startswith('det-')]:
            print('\nDetection runs:')
            for old, new in self.ids.items():
                if not any(v.legacy == old for v in self.versions):
                    print(f'  {old:<40} -> detections/{new}')
        for seq in self.sequences:
            info = self.scene_info(seq)
            print(f'\n{seq.scene}/scene.json: active {info["active_version"]}, previous {info["previous_version"]}, base {info["base_version"]}')
        for scene, poses, stamp in self.odometry:
            print(f'Odometry: {rel(poses)} -> {scene}/odometry/odometry_{stamp}.csv (+ .json)')
        print('\nCopied:')
        for src, dst, _ in self.copies:
            print(f'  {rel(src):<60} -> {dst.as_posix()}')
        print('\nRenamed / moved:')
        for src, dst in self.moves:
            print(f'  {rel(src):<60} -> {rel(dst)}')
        print(f'\nMoved into _legacy_backup_{self.stamp}/: {", ".join(sorted({rel(p) for p in self.legacy}))}')
        if self.untouched:
            print(f'Left as they are (not part of the old layout): {", ".join(self.untouched)}')
        for note in self.notes:
            print(f'NOTE: {note}')
        for error in self.errors:
            print(f'ERROR: {error}')

    # ----------------------------------------------------------------- apply
    def copy(self, src: Path, dst: Path, rewrite: bool) -> None:
        if src.is_dir():
            for item in sorted(src.rglob('*')):
                if item.is_file():
                    self.copy(item, dst / item.relative_to(src), rewrite)
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.name == 'pipeline_state.json':
            state = self.remap(read_json(src, {}) or {})
            for entry in state.get('published') or []:
                match = re.fullmatch(r'backups/.+?_before_(.+)_(\d{8}-\d{6})\.zip', str(entry.get('backup') or ''))
                if match:
                    entry['backup'] = f'scenes/{dst.parent.name}/backups/{stamp_from_legacy(match.group(2))}_before_{self.ids.get(match.group(1), match.group(1))}.zip'
            write_json(dst, state, indent=None)
        elif rewrite and src.suffix == '.json':
            dst.write_text(self.rewrite_json_text(src.read_text(encoding='utf-8-sig')), encoding='utf-8')
        elif rewrite and src.suffix == '.sqlite':
            shutil.copy2(src, dst); self.rewrite_history(dst)
        else:
            shutil.copy2(src, dst)

    def rewrite_history(self, path: Path) -> None:
        db = sqlite3.connect(path)
        try:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='actions'").fetchone():
                cols = [r[1] for r in db.execute('PRAGMA table_info(actions)')]
                if 'payload' in cols:
                    for rowid, payload in db.execute('SELECT rowid, payload FROM actions').fetchall():
                        if payload and any(old in payload for old in self.ids):
                            db.execute('UPDATE actions SET payload=? WHERE rowid=?', (json.dumps(self.remap(json.loads(payload))), rowid))
                    db.commit()
        finally:
            db.close()

    def apply(self) -> None:
        stage = self.root / f'.migration_{self.stamp}'
        stage.mkdir()
        print(f'Building the new folders in {stage.name}/ ...', flush=True)
        for seq in self.sequences:
            scene = SceneLayout(stage, seq.scene)
            write_json(scene.scene_file, self.scene_info(seq))
        for k, v in enumerate(self.versions, 1):
            seq = self.by_scene(v.scene); scene = SceneLayout(stage, v.scene)
            frames = v.source / 'frames'; target = scene.frames_dir(v.new); target.mkdir(parents=True)
            for i, path in sorted(frame_files(frames).items()):
                text = path.read_text(encoding='utf-8')
                (target / path.name).write_text(self.rewrite_json_text(text), encoding='utf-8')
            write_json(scene.version_file(v.new), self.version_info(v, seq))
            for extra in sorted(v.source.iterdir()) if v.legacy is not None else []:
                if extra.name not in ('frames', 'run.json'):
                    self.copy(extra, scene.version_dir(v.new) / extra.name, True)
            print(f'  [{k}/{len(self.versions)}] {v.new}: {v.frames} frames', flush=True)
        for src, dst, rewrite in self.copies:
            self.copy(src, stage / dst, rewrite)
        for scene_name, poses, stamp in self.odometry:
            with np.load(poses, allow_pickle=False) as data:
                T = data['T_map_from_lidar']; stamps = data['timestamps_ns']; review = data['review_required']
                info = {k: str(data[k]) for k in data.files if data[k].ndim == 0}
            info.update(legacy_source=poses.relative_to(self.root).as_posix(), converted=datetime.now(timezone.utc).isoformat())
            summary = poses.parent / 'summary.json'
            if summary.is_file():
                info['summary'] = read_json(summary, {})
            csv_path, _ = write_odometry(SceneLayout(stage, scene_name).odometry, stamp, T, stamps, review, info)
            back = read_odometry(csv_path); error = float(np.abs(back['poses'] - T).max())
            if error >= 1e-9 or not np.array_equal(back['timestamps_ns'], stamps) or not np.array_equal(back['review_required'], review):
                raise RuntimeError(f'Odometry CSV does not reproduce {poses} (max error {error}); nothing was changed, {stage.name}/ can be deleted')
            print(f'  odometry {csv_path.name}: max round-trip error {error:.1e}', flush=True)
        # verify the staged tree before touching the project
        for v in self.versions:
            have = len(frame_files(SceneLayout(stage, v.scene).frames_dir(v.new)))
            if have != v.frames:
                raise RuntimeError(f'{v.new}: {have} of {v.frames} frames staged; nothing was changed, {stage.name}/ can be deleted')
        print('Moving into place ...', flush=True)
        backup = self.root / f'_legacy_backup_{self.stamp}'; backup.mkdir()
        (self.root / 'scenes').mkdir(exist_ok=True)
        for scene_dir in (stage / 'scenes').iterdir():
            shutil.move(str(scene_dir), str(self.root / 'scenes' / scene_dir.name))
        for item in sorted((stage / 'runtime').rglob('*')) if (stage / 'runtime').is_dir() else []:
            target = self.root / 'runtime' / item.relative_to(stage / 'runtime')
            if item.is_file() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(item), str(target))
        for src, dst in self.moves:
            if dst.exists() and not any(dst.iterdir()):
                dst.rmdir()
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(src), str(dst))
        for item in sorted(set(self.legacy), key=lambda p: len(p.parts), reverse=True):
            if item.exists():
                target = backup / item.relative_to(self.root); target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), str(target))
        project = read_json(self.layout.project_file, None)
        if project is not None:
            shutil.copy2(self.layout.project_file, backup / 'project.json')
            project['layout'] = LAYOUT_VERSION
            write_json(self.layout.project_file, project)
        shutil.rmtree(stage)
        try:
            self.layout.ensure()
        except OSError as error:  # e.g. Docker Desktop keeps a path reserved while an old container still mounts it
            print(f'Could not create the empty project folders ({error}); the API creates them when it opens the project.')
        print(f'Done. Old items are in {backup.name}/ ({sum(1 for p in backup.rglob("*") if p.is_file())} files).')
        print('Then let the services use it: docker compose up -d   and   docker compose restart api')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('project', help='project folder (inside the API container, e.g. /annotation-v1)')
    parser.add_argument('--apply', action='store_true', help='convert (without it: only print the plan)')
    parser.add_argument('--scene', help='scene that run folders in the project root belong to, when there are several')
    args = parser.parse_args(argv)
    root = Path(args.project).resolve()
    if not (root / 'project.json').is_file():
        print(f'{root} is not a project folder (no project.json).'); return 2
    layout = ProjectLayout(root)
    if (root / 'scenes').is_dir() and any((root / 'scenes').iterdir()):
        print(f'{root} already has scenes/ (layout {LAYOUT_VERSION}). To convert again, move scenes/ away '
              'or restore the old items from _legacy_backup_<time>/ first.')
        return 1
    if not layout.legacy_items():
        print(f'Nothing to convert in {root}.'); return 0
    migration = Migration(root, args.scene)
    migration.discover()
    if not migration.errors:
        migration.check()
    migration.print_plan()
    if migration.errors:
        print('\nNot converted: fix the errors above and run again.'); return 2
    if not args.apply:
        print('\nDry run: nothing was changed. Run again with --apply to convert.'); return 0
    migration.apply()
    return 0


if __name__ == '__main__':
    sys.exit(main())
