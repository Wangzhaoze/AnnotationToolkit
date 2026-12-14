"""Where everything of an annotation project lives, and how it is named (project layout 2).

All other services build their paths through this module.

    <project>/
      README.md                     explains this layout (written when a project is opened)
      project.json                  project state: dataset, UI state ("layout": 2)
      calibration/<scene>/          accepted sensor calibration (read-only for the services)
      checkpoints/<family>/         model weights for the inference worker
      scenes/<scene>/               everything annotated for one scene, see SceneLayout
      cache/<scene>/                rebuildable: points/, radar_maps/, studio_index/
      runtime/                      app_state/, jobs/, logs/ of the running services

Versions, detection runs and snapshots are named by their UTC creation time,
``YYYY-MM-DD_HH-MM-SS``; a version adds its kind: ``2026-11-28_17-24-07_tracking``.
"""
from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

LAYOUT_VERSION = 2
STAMP_FORMAT = '%Y-%m-%d_%H-%M-%S'
STAMP_PATTERN = re.compile(r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}')
# base: the scene's first annotations; tracking: published by Detection & Tracking;
# edits: Annotation Studio changes on top of another version; camera-review: camera review changes;
# csv-import: an imported tracklist CSV; lidar-tracking: a tracking job of the inference worker.
VERSION_KINDS = ('base', 'tracking', 'edits', 'camera-review', 'csv-import', 'lidar-tracking')
TRACKLIST_PREFIX = 'tracklist_'
ODOMETRY_PREFIX = 'odometry_'
_LEGACY_STAMP = re.compile(r'(\d{8})-?(\d{6})')
_lock = threading.RLock()


def utc_stamp(when: datetime | None = None) -> str:
    return (when or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime(STAMP_FORMAT)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stamp_from_legacy(legacy_id: str) -> str | None:
    """``trk-20261128-172407`` / ``det-20261123-170947`` / ``csv-...`` -> ``2026-11-28_17-24-07``."""
    match = _LEGACY_STAMP.search(legacy_id or '')
    if not match:
        return None
    try:
        return utc_stamp(datetime.strptime(match.group(1) + match.group(2), '%Y%m%d%H%M%S').replace(tzinfo=timezone.utc))
    except ValueError:
        return None


def stamp_from_iso(text: str | None) -> str | None:
    try:
        return utc_stamp(datetime.fromisoformat(str(text)))
    except (TypeError, ValueError):
        return None


def check_name(name: str, what: str = 'name') -> str:
    """A single, plain path component (no separators, no ``..``)."""
    if not name or Path(name).name != name or name in ('.', '..') or '\\' in name:
        raise ValueError(f'Invalid {what}: {name!r}')
    return name


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return default


def write_json(path: Path, value, indent: int | None = 2) -> None:
    """Write atomically (temporary file, then rename)."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex[:8]}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=indent), encoding='utf-8')
    os.replace(temp, path)


def unique_id(base: str, taken) -> str:
    """``base``, or ``base_2``, ``base_3`` ... when ``taken(name)`` says it exists."""
    name, n = base, 1
    while taken(name):
        n += 1; name = f'{base}_{n}'
    return name


def version_id(kind: str, when: datetime | None = None) -> str:
    if kind not in VERSION_KINDS:
        raise ValueError(f'Unknown version kind {kind!r}')
    return f'{utc_stamp(when)}_{kind}'


# ----------------------------------------------------------------- snapshots
def write_snapshot(directory: Path, prefix: str, suffix: str, text: str, when: datetime | None = None) -> Path:
    """Write ``<prefix><UTC time><suffix>`` and remove the older files of that prefix in ``directory``."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{prefix}{utc_stamp(when)}{suffix}'
    temp = directory / f'.{path.name}.{uuid4().hex[:8]}.tmp'
    temp.write_text(text, encoding='utf-8', newline='')
    os.replace(temp, path)
    for old in directory.glob(f'{prefix}*{suffix}'):
        if old != path and STAMP_PATTERN.fullmatch(old.name[len(prefix):-len(suffix)] if suffix else old.name[len(prefix):]):
            old.unlink(missing_ok=True)
    return path


def latest_snapshot(directory: Path, prefix: str, suffix: str) -> Path | None:
    names = sorted(p for p in Path(directory).glob(f'{prefix}*{suffix}')
                   if STAMP_PATTERN.fullmatch(p.name[len(prefix):len(p.name) - len(suffix)]))
    return names[-1] if names else None


def write_tracklist_snapshot(version_dir: Path, text: str, when: datetime | None = None) -> Path:
    """``tracklist_<UTC time>.csv`` in a version folder; the previous snapshot is replaced."""
    return write_snapshot(version_dir, TRACKLIST_PREFIX, '.csv', text, when)


# ---------------------------------------------------------------------- scene
class SceneLayout:
    """``scenes/<scene>/`` of a project.

        scene.json                    sequence id, frames, classes, active/previous/base version
        versions/<id>/                one folder per annotation version
          version.json                id, kind, status, created, parent, method ...
          report.json                 statistics of a tracking or import run
          tracklist_<time>.csv        every box the version shows (with its parents), for reading
          frames/<frame>.json         the annotations of each frame the version contains
        detections/<time>/            raw detection results (Detection & Tracking)
        odometry/odometry_<time>.csv  full-SE3 LiDAR poses per frame (+ .json with their source)
        pipeline_state.json           Detection & Tracking settings and pending results
        history/                      studio_history.sqlite, actions/, archive/ (Studio undo history)
        camera_review/ camera_inference/ camera_semantic/
        backups/<time>_before_<version>.zip   made before a new version is published
    """

    def __init__(self, project_root: Path, name: str):
        self.project = Path(project_root); self.name = check_name(name, 'scene')
        self.root = self.project / 'scenes' / self.name

    # paths
    @property
    def scene_file(self) -> Path:
        return self.root / 'scene.json'

    @property
    def versions(self) -> Path:
        return self.root / 'versions'

    def version_dir(self, vid: str) -> Path:
        return self.versions / check_name(vid, 'version')

    def version_file(self, vid: str) -> Path:
        return self.version_dir(vid) / 'version.json'

    def frames_dir(self, vid: str) -> Path:
        return self.version_dir(vid) / 'frames'

    def frame_file(self, vid: str, frame_index: int) -> Path:
        return self.frames_dir(vid) / f'{int(frame_index):06d}.json'

    def report_file(self, vid: str) -> Path:
        return self.version_dir(vid) / 'report.json'

    @property
    def detections(self) -> Path:
        return self.root / 'detections'

    def detection_dir(self, run: str) -> Path:
        return self.detections / check_name(run, 'detection run')

    @property
    def odometry(self) -> Path:
        return self.root / 'odometry'

    @property
    def pipeline_state(self) -> Path:
        return self.root / 'pipeline_state.json'

    @property
    def history(self) -> Path:
        return self.root / 'history'

    @property
    def history_db(self) -> Path:
        return self.history / 'studio_history.sqlite'

    @property
    def actions(self) -> Path:
        return self.history / 'actions'

    @property
    def history_archive(self) -> Path:
        return self.history / 'archive'

    @property
    def camera_review(self) -> Path:
        return self.root / 'camera_review'

    @property
    def camera_inference(self) -> Path:
        return self.root / 'camera_inference'

    @property
    def camera_semantic(self) -> Path:
        return self.root / 'camera_semantic'

    @property
    def backups(self) -> Path:
        return self.root / 'backups'

    @property
    def cache(self) -> Path:
        return self.project / 'cache' / self.name

    @property
    def studio_index_cache(self) -> Path:
        return self.cache / 'studio_index'

    # scene.json
    def read_scene(self) -> dict:
        return read_json(self.scene_file, {}) or {}

    def update_scene(self, **fields) -> dict:
        with _lock:
            scene = self.read_scene(); scene.update(fields); scene['layout'] = LAYOUT_VERSION; scene['updated_at'] = now_iso()
            write_json(self.scene_file, scene)
            return scene

    # versions
    def list_versions(self) -> list[str]:
        if not self.versions.is_dir():
            return []
        return sorted(p.name for p in self.versions.iterdir() if p.is_dir() and not p.name.startswith('.'))

    def has_version(self, vid: str) -> bool:
        return self.version_file(vid).is_file() or self.frames_dir(vid).is_dir()

    def read_version(self, vid: str | None) -> dict:
        return (read_json(self.version_file(vid), {}) or {}) if vid else {}

    def write_version(self, vid: str, info: dict) -> dict:
        info = dict(info, id=vid); write_json(self.version_file(vid), info)
        return info

    def update_version(self, vid: str, **fields) -> dict:
        with _lock:
            return self.write_version(vid, dict(self.read_version(vid), **fields))

    def parent_of(self, vid: str | None) -> str | None:
        info = self.read_version(vid)
        return info.get('parent', info.get('parent_layer'))

    def chain(self, top: str | None) -> list[str]:
        """``top`` and its parents, nearest first."""
        out, vid = [], top
        while vid and vid not in out:
            out.append(vid); vid = self.parent_of(vid)
        return out

    def find_child(self, kind: str, parent: str | None) -> str | None:
        """Newest version of ``kind`` made on top of ``parent``."""
        found = [v for v in self.list_versions() if (info := self.read_version(v)).get('kind') == kind and info.get('parent') == parent]
        return found[-1] if found else None

    def new_version_id(self, kind: str, when: datetime | None = None) -> str:
        return unique_id(version_id(kind, when), lambda name: self.version_dir(name).exists())

    def new_detection_id(self, when: datetime | None = None) -> str:
        return unique_id(utc_stamp(when), lambda name: self.detection_dir(name).exists())

    def latest_tracklist(self, vid: str) -> Path | None:
        return latest_snapshot(self.version_dir(vid), TRACKLIST_PREFIX, '.csv')


# -------------------------------------------------------------------- project
class ProjectLayout:
    def __init__(self, root: Path):
        self.root = Path(root)

    @property
    def project_file(self) -> Path:
        return self.root / 'project.json'

    @property
    def readme(self) -> Path:
        return self.root / 'README.md'

    @property
    def scenes(self) -> Path:
        return self.root / 'scenes'

    @property
    def cache(self) -> Path:
        return self.root / 'cache'

    @property
    def calibration(self) -> Path:
        return self.root / 'calibration'

    @property
    def checkpoints(self) -> Path:
        return self.root / 'checkpoints'

    @property
    def runtime(self) -> Path:
        return self.root / 'runtime'

    @property
    def jobs(self) -> Path:
        return self.runtime / 'jobs'

    @property
    def logs(self) -> Path:
        return self.runtime / 'logs'

    def scene(self, name: str) -> SceneLayout:
        return SceneLayout(self.root, name)

    def legacy_items(self) -> list[str]:
        """Folders of the layout before version 2 (``annotations/<sequence>``, ``trk-*`` ...)."""
        names = ('annotations', 'detection_runs', 'camera_review_runs', 'camera_runs', 'pipeline_runs', 'tracking_runs', 'ckpts', 'runtime_state',
                 'lidar_tracking_v1', 'odometry', 'backups', 'logs')
        found = [n for n in names if (self.root / n).exists()]
        if self.root.is_dir():
            found += sorted(p.name for p in self.root.iterdir() if p.is_dir() and (re.fullmatch(r'(trk|csv|det)-\d{8}-\d{6}.*', p.name)
                                                                                    or (p / 'manifest.json').is_file()))
        return found

    def ensure(self) -> None:
        for path in (self.scenes, self.cache, self.jobs, self.logs):
            path.mkdir(parents=True, exist_ok=True)
        if not self.readme.is_file():
            self.readme.write_text(README, encoding='utf-8')


README = """# Annotation project / 标注项目

Open this folder as the project in Annotation Studio. Folder and file names with a time use UTC,
`YYYY-MM-DD_HH-MM-SS`. 在 Annotation Studio 中把这个文件夹作为项目打开；带时间的名字都是 UTC 时间。

```
project.json                       project state (dataset, UI) / 项目状态
calibration/<scene>/               sensor calibration / 传感器标定
checkpoints/<family>/              model weights for the worker / 模型权重
scenes/<scene>/
  scene.json                       sequence id, frames, active / previous / base version / 当前、上一个、基础版本
  versions/<time>_<kind>/          one folder per annotation version / 每个标注版本一个文件夹
    version.json                   kind, status, parent version, method / 类型、状态、父版本、方法
    report.json                    tracking or import statistics / 跟踪或导入统计
    tracklist_<time>.csv           every box this version shows, one row per box / 该版本生效的全部框
    frames/<frame>.json            stored annotations (read and written by the program) / 程序读写的逐帧标注
  detections/<time>/               raw detection results / 检测原始结果
  odometry/odometry_<time>.csv     LiDAR poses per frame (+ .json: world frame, calibration) / 里程计位姿
  odometry/reports/                odometry build reports / 里程计生成报告
  pipeline_state.json              Detection & Tracking settings / 检测与跟踪面板设置
  history/                         Studio undo history and archives / 撤销历史与归档
  camera_review/ camera_inference/ camera_semantic/
  backups/<time>_before_<version>.zip   made before publishing a new version / 发布前自动备份
cache/<scene>/                     rebuildable cache, safe to delete / 缓存，可删除，会自动重建
runtime/                           state of the running services (jobs, logs) / 运行时状态
```

Version kinds / 版本类型: `base` first annotations / 初始标注, `tracking` Detection & Tracking result / 检测与跟踪结果,
`edits` Studio changes (only changed frames; the rest comes from the parent) / Studio 修改（只存改动的帧，其余来自父版本）,
`camera-review`, `csv-import`, `lidar-tracking`.

The CSV files are snapshots written by the program; to load an edited tracklist use *Import CSV* in the Studio.
CSV 文件是程序自动生成的快照；修改后的 tracklist 请在 Studio 中用“导入 CSV”载入。
"""
