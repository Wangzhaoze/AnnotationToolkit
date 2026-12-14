# <div align="center">**AnnotationToolkit**</div>

<p align="center">
    <a href="https://wangzhaoze.github.io/">Zhaoze Wang</a>
</p>

  
<div align=center>
    <img src="https://img.shields.io/badge/Python-3.11.16-3776AB.svg?style=for-the-badge&logo=python" alt="python">
    <img src=https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C.svg?style=for-the-badge&logo=pytorch>
    <img src="https://img.shields.io/badge/Docker-gray?style=for-the-badge&logo=docker&logoColor=white&labelColor=%23007FFF" alt="Docker">
    <img src=https://img.shields.io/badge/CUDA-12.8+-76B900?style=for-the-badge&logo=nvidia&logoColor=white>
    
</div>

</bn>
AnnotationToolkit is a web-based annotation and automation workspace for multi-sensor perception data. It focuses on fast hybrid 3D bounding box annotation: model-assisted 3D detection and LiDAR tracking label every frame, camera-assisted review flags likely false positives, misses and misfits, and **Annotation Studio** lists every track with its problems so a reviewer fixes them object by object.


## GUI Overview

Annotation Studio runs on two synchronized ports, one per monitor.

**:3400 · view** — LiDAR 3D, bird's-eye view, camera with projected boxes and SAM3 masks, radar, timeline. The open object is white, its LiDAR returns are highlighted, every other object is faded.

![Annotation Studio, view port](docs/images/studio-view.jpg)


## 1. Build And Launch

The repository holds source code and small configuration only. Everything heavy or local stays out of git:
model weights are **assets** (downloaded with `tools/atk.py` from a private Hugging Face bucket),
compiled code is built inside the Docker images, and annotation projects stay on your machine.

### 1.1 Requirements

- Docker with Compose v2, an NVIDIA GPU and Docker GPU support (Docker Desktop with the WSL2 backend, or
  Docker Engine + NVIDIA Container Toolkit)
- Python 3.10+ on the host (only the standard library; runs `tools/atk.py`)
- Hugging Face CLI with read access to the asset bucket: `pip install -U "huggingface_hub[cli]"`, `hf auth login`
- The raw datasets on the host; optional HTTP/HTTPS proxy variables if builds need them

### 1.2 First Setup

```bash
git clone https://github.com/Wangzhaoze/AnnotationToolkit
cd AnnotationToolkit
git config core.hooksPath .githooks          # pre-commit check: no weights, build outputs or secrets
python tools/atk.py init --projects-root D:/Datasets/RaDelft/annotation_v1 --dataset-root D:/Datasets/RaDelft \
                          --bucket wangzhaoze/AnnotationToolkit_Assets
python tools/atk.py doctor                  # checks Docker, GPU, hf login, .env, assets, disk space
python tools/atk.py assets pull             # groups from ATK_ASSET_GROUPS (default lidar); -g all for everything
python tools/atk.py build                   # = docker compose build: worker dependency layer first (about an hour), then all images
python tools/atk.py up                      # prints the local and LAN addresses
```

`init` writes `.env` (local paths and settings, never committed; template `.env.example`). Without it,
compose keeps everything inside `./local/`.

The images are built from source with plain Docker Compose (`python tools/atk.py build` runs the same command and
can retry it):

```bash
docker builder prune -af          # optional: forget all cached build steps, to build truly from scratch
docker compose build --no-cache   # worker-deps, then worker-base on top of it, api, studio, studio-edit
docker compose up -d
```

`worker-deps` (`docker/worker-deps/Dockerfile`: CUDA 12.8, Python 3.11, PyTorch, spconv and the vendored projects'
requirements) is a build-only service: compose builds it before `worker-base`, whose Dockerfile starts
`FROM worker-deps`, and never starts it. The first build takes about an hour; afterwards cached steps are reused.
To use the prebuilt copy on Docker Hub instead, set
`ATK_WORKER_DEPS=docker-image://wangzhaoze/radar-annotation-toolkit-worker-base-deps:cu12.8-cudnn-devel-ubuntu22.04-py3.11`
in `.env` (or `python tools/atk.py build --prebuilt-deps`) and build the other services
(`docker compose build worker-base api studio studio-edit`). On machines where compilers crash at random,
`python tools/atk.py build --retries 3` (or `ATK_BUILD_RETRIES`) repeats a failed build; finished steps are cached.
`python tools/atk.py down` / `logs` stop the services and follow their logs.

### 1.3 Repository Layout

```
apps/studio/                    Annotation Studio (web UI)
services/api/                   FastAPI backend (project layout, Studio, pipeline, tools/migrate_project_layout)
services/datasets/<name>/       dataset plugins: adapter, OpenPCDet configs, calibration
services/workers/base/          inference worker: worker_base/, tracking/, yolo/
  vendor/                       our maintained versions of OpenPCDet and WildDet3D (source only, see VENDOR.md)
configs/pipelines/              detection & tracking pipeline settings
docker/worker-deps/             CUDA/Python dependency layer of the worker image
assets/manifest.json            model weights: path, group, size, sha256, origin, license
tools/atk.py                   setup, build, run and asset commands
scripts/                        maintained scripts; scripts/archive/ holds one-off analyses (not maintained)
local/                          default local workspace (ignored): projects, runtime state, datasets
```

### 1.4 Assets (Model Weights)

`assets/manifest.json` lists every weight file with its sha256; the files live in the private bucket
`hf://buckets/wangzhaoze/AnnotationToolkit_Assets` under the same paths and are downloaded to `assets/`
(`ATK_ASSETS_ROOT`), which the worker mounts read-only.

| Group | Contents | Size |
|---|---|---|
| `lidar` | OpenPCDet: PV-RCNN, SECOND, PointPillars, CenterPoint, VoxelNeXt | 167 MB |
| `pointnet` | in-view point classifiers | 17 MB |
| `camera` | YOLO26 detection / segmentation, SAM 3 | 3.4 GB |
| `wilddet3d` | WildDet3D | 4.5 GB |

```bash
python tools/atk.py assets status                 # what is present
python tools/atk.py assets pull -g camera         # download (to .part, renamed after the sha256 matches)
python tools/atk.py assets verify                 # re-check the sha256 of local files
python tools/atk.py assets add my.pth -g lidar --path checkpoints/openpcdet/my.pth --origin "..." --license "..."
python tools/atk.py assets push                   # upload what the bucket does not have (asks first)
python tools/atk.py assets adopt <folder>         # move existing local copies in, matched by sha256
```

A file in the bucket is never replaced: register new weights under a new name so older manifests keep
working. Commit the updated `assets/manifest.json` together with the code that uses it.

### 1.5 Start Services

`python tools/atk.py up` (or `docker compose up -d`). Everything the services write lives in the
annotation project folder `RADELFT_ANNOTATION_ROOT` (mounted at `/annotation-v1`; see 1.6), runtime
state in `<project>/runtime` (override with `TOOLBOX_STATE_ROOT`). Annotation projects are never
committed: keep them outside the repository or under `local/`.

Open the toolkit:

- Annotation Studio, two synchronized ports: http://localhost:3400 (view: 3D / BEV / camera / radar) and
  http://localhost:3401 (edit: track list / three-view / camera / detection & tracking). Open one per monitor;
  either port can show any panel (layout button at the top right). The left rail holds the data views (3D, BEV,
  camera, radar) above the line and the annotation tools (tracks, detection & tracking, automation, three-view,
  history) below it; the top-right buttons are icons, named on hover.
- API: http://localhost:8000
- Worker Base: http://localhost:8010

**Local network**: all ports listen on every network interface, so other machines on the LAN open
`http://<host IP or name>:3400` and `:3401` (e.g. `http://192.168.1.20:3400`). The "Windows" menu links
to the other port on the same address the browser used. Every window, from any machine, joins the
same sync relay; add `?sync=off` for a standalone window. There is no login: anyone who can reach
the ports can view and edit the annotations, and the API (:8000) and worker (:8010) are reachable
too, so only run it on a trusted network (or block those ports in the host firewall).

### 1.6 Project Folder

Open `/annotation-v1` as the project in the Studio (*Data* → project). Names with a time are UTC,
`YYYY-MM-DD_HH-MM-SS`; the folder's own `README.md` explains it as well
(`services/api/app/services/project_layout.py` builds every path):

```
annotation_v1/
  project.json                        project state (dataset, UI), "layout": 2
  calibration/<scene>/                accepted calibration (read-only for the services)
  scenes/<scene>/
    scene.json                        sequence id, frames, active / previous / base version
    versions/<time>_<kind>/           one folder per annotation version
      version.json                    kind, status, parent version, method, source runs
      report.json                     tracking / import statistics
      tracklist_<time>.csv            every box the version shows (same columns as Export CSV)
      frames/<frame>.json             stored annotations, read and written by the program
    detections/<time>/                raw detections of Detection & Tracking
    odometry/odometry_<time>.csv      full-SE3 LiDAR poses (+ .json: world frame, calibration hash)
    odometry/reports/                 odometry build and audit reports
    pipeline_state.json               Detection & Tracking settings and staged result
    history/                          Studio undo history (studio_history.sqlite, actions/, archive/)
    camera_review/ camera_inference/ camera_semantic/
    backups/<time>_before_<version>.zip
  cache/<scene>/{points,radar_maps,studio_index}/   rebuildable, safe to delete
  runtime/                            app_state/, jobs/, logs/
```

Version kinds: `base` (the scene's first annotations), `tracking` (published Detection & Tracking
result), `edits` (Studio changes: only the changed frames, the rest comes from the parent
version), `camera-review`, `csv-import`, `lidar-tracking`. A version shows its own frames and,
for the others, its parent's. The CSV snapshots are written by the program (the active version's
a few seconds after the last edit); to load an edited tracklist use *Import CSV*.

Projects in the older layout (`annotations/<sequence id>/tracking_runs`, `trk-*` folders,
`ckpts/`, `odometry/<scene>/lidar_tracking_v1/poses.npz`) are refused when opened; convert them
once (the first command only prints the plan; every old item is kept in `_legacy_backup_<time>/`;
weights found in the project are moved in with `python tools/atk.py assets adopt <backup>/ckpts`):

```bash
docker compose exec api python -m app.tools.migrate_project_layout /annotation-v1
docker compose exec api python -m app.tools.migrate_project_layout /annotation-v1 --apply
```

### RaDelft Scene6 v4

The RaDelft plugin includes the accepted Scene6 v4 calibration and its matching
scan-motion cache under `services/datasets/radelft/calibration/Scene6`.
The dataset is mounted read-only; generated point clouds and radar previews are
stored under `<project>/cache/<scene>/points` and `radar_maps`. Radar previews are generated on demand by
default; set `RADELFT_RAMAP_PREPROCESS_ON_LOAD=1` to preprocess the full sequence.

The adapter preserves the v4 rectified intrinsics and static sensor matrices,
deskews organized LiDAR scans to their header time, and aligns box projection to
the matched camera timestamp. Both model inference and display use that corrected
point geometry. No additional hand-tuned rotations are applied. Existing annotations
made under older calibration/point timing have a different sequence identity.

For a reproducible example, load RaDelft / Scene6 and inspect LiDAR index 610
(the timeline shows frame 611 because it counts from one). The project is
`D:/Datasets/RaDelft/annotation_v1` (`/annotation-v1`); exported results are written to
`reports/radelft_scene6_v4` (generated locally, not versioned). Run `python scripts/archive/radelft_v4_demo.py --frame 610`
after opening/loading the sequence to reproduce the real PV-RCNN inference and
camera overlay. Detections are proposals, not reviewed ground truth.

Adapter geometry tests run without GPU:

```bash
docker compose run --rm --no-deps api python -m unittest discover -s tests -v
```

The current complete Scene6 baseline is managed in
`D:/Datasets/RaDelft/annotation_v1` (open its `index.html`). This directory is the
editable Toolbox project, with all 2793 frame records, frozen exports, accepted
calibration, navigation audit and derived point caches.
The active deployment mounts that directory's calibration (`RADELFT_CALIBRATION_ROOT`);
`TOOLBOX_STATE_ROOT` (default `<project>/runtime`) stores runtime state within the bundle. Raw Scene6 remains
read-only at its existing location. PV-RCNN proposals use score >=0.3 and the
frontal KITTI input ROI x=[0,70.4], y=[-40,40], z=[-3,1] metres. They are unreviewed
and have no persistent track IDs; frame coverage does not imply 360-degree labels.

Scene6 now also has a separate LiDAR-only offline tracking version. The tracker
adapts CamLabel3D's class-wise assignment, tracklet joining and offline trajectory
smoothing to full-SE3 LiDAR map poses (`scenes/Scene6/odometry/odometry_<time>.csv`, written by
`scripts/build_radelft_tracking_odometry.py`; the API reads the newest one). It accepts original detections strictly
above score 0.5, uses robust fixed track dimensions, and validates interpolation
and past/future propagation against the actual LiDAR points. Its fixed scene map
preserves vertical motion and is not surveyed geodetic ground truth.

Open `annotation_v1/tracking/Scene6/lidar_only_v1/index.html` for the full-scene
comparison video, track summary, provenance and validation. Tracking publishes a
complete new version (`active_version` in `scene.json`); earlier versions remain intact. The
Studio top bar shows the version it writes to; manual box edits go to a child `edits` version and
are protected from the next automatic run.
Use the full scene for scene-wide identities; partial runs have a separate ID
namespace and need identity review at their range boundaries.

### Annotation Studio

`apps/studio` is the toolkit's user interface (React + TypeScript + three.js, dockable
panels). It talks to the API through `/api` (nginx in the `studio` / `studio-edit`
containers); its review and editing endpoints are `/studio/*` in
`services/api/app/routers/studio.py`.

- **Data and annotations** are separate entries in the top bar. *Data* (dataset and scene,
  read-only sensor data) opens or creates the project folder and loads a scene. *Annotations*
  (the active annotation version) exports and imports the whole scene as **one tracklist CSV**:
  *Export CSV* downloads every saved box (in edit mode unsaved changes are saved first; also in
  the command palette), *Import CSV* replaces the scene's annotations with a CSV after backing
  up the current ones (same backup and history archive as *Publish*; every window reloads).
  One row per box (`services/api/app/services/studio_tracklist.py`):

  | column | |
  |---|---|
  | `scene`, `timestamp` | scene name and LiDAR time (unix s); checked on import when present |
  | `frame_index` | 0-based frame |
  | `track_id`, `class` | object ID; car, van, truck, bus, pedestrian, bicycle, motorcycle |
  | `x`, `y`, `z` | box centre in that frame's LiDAR frame (m) |
  | `length`, `width`, `height` | box size (m), length along the heading |
  | `yaw`, `pitch`, `roll` | radians |
  | `score`, `motion`, `motion_source`, `source`, `box_id` | detector score (0 for fills), static / dynamic / uncertain, `manual` when set by hand or `tracking` when set by the tracking step, detected / manual / static_fill / interpolated / predicted, box ID |

  Import needs `frame_index`, `track_id`, `class` and `x` .. `yaw`; it refuses unknown classes,
  two boxes of one track in a frame, frames outside the scene and timestamps of another scene.
  API: `GET /studio/{sid}/tracklist.csv`, `POST /studio/{sid}/tracklist?name=<file>` (CSV body).
- **View / edit mode**: the toggle at the top right (`Ctrl+E`, shared by all windows). View
  mode shows the latest annotations and refuses every change (no gizmo, read-only three-view
  and object detail, quick actions greyed out); only edit mode changes annotations.
- **Synchronized views**: LiDAR 3D (perspective / BEV / chase), camera with projected boxes,
  SAM3 masks and LiDAR overlay, radar, box three-view editor, whole-sequence timeline heatmap.
  The open object is white, other boxes fade (`H`).
- **Track list**: every track with its motion (static / moving / uncertain: from its map
  positions, unless set by hand), class and open problems, plus camera-seen objects that have
  no box (missed objects). Filters by status, motion, class and problem type; `[` / `]` jump
  between objects with open problems. Each row has quick actions: a green check (Done: close
  its problems) and Ignore on rows with open problems, a red cross (delete the whole track,
  after a confirmation) and an arrow that unfolds / folds the object's detail under the row.
  The open object and its detail have their own background.
- **Object detail** (unfolded in the track list), in this order: *Range* (the track over its
  frames in colours: detected, static fill, manual, frames without a box, problems below, the
  shown frame; hover for the frame number, click to go there), *Problems* (with the frames
  they occur in), *Motion* (moving / static, *Pin and fill*), *Class*, *9-DoF pose* (size L W H
  for every frame; position X Y Z and heading yaw / pitch / roll in the shown frame) and
  *Track actions* (merge into another track ID). Save / Revert appear while the object has
  unsaved changes. **New object** in the track list adds a box in this frame with its own
  one-frame track ID (missed detections).
- **Problem checks**: camera review (class mismatch, missed object, box off target, box too
  large / small, ground-like false positive) and LiDAR checks (duplicate boxes, fragmented
  tracks, heading flips, yaw / size / position jumps, weak point support, short tracks,
  unsupported fills, class flicker). Static objects are not judged by the camera (occlusion
  misleads it).
- **Detection & tracking** (panel of the same name): four separate steps with editable
  settings, kept per scene in `scenes/<scene>/pipeline_state.json`.
  *Detection* runs every enabled model on every frame and keeps all its boxes (score >= 0.1)
  with the LiDAR returns inside them (`scenes/<scene>/detections/<time>/raw`), so the later steps
  re-run without inference. Per model: which model classes become which annotation class, the
  box score threshold and the track peak score (defaults: PV-RCNN KITTI car / pedestrian /
  bicycle, boxes >= 0.5, tracks with a box >= 0.6; VoxelNeXt nuScenes truck -> van / bus /
  motorcycle, boxes >= 0.3, tracks with a box >= 0.5). *Filter*: *only objects ahead* (on by
  default: a box is left out only when all 8 corners are behind the sensor, x <= 0 in the
  LiDAR frame, not by its centre), range, minimum returns, class competition within a model (nuScenes `car` beats `truck` on the same
  object) and overlaps between models (later model or higher score); *Preview* counts what
  passes. *Tracking* links boxes into track IDs (map-frame assignment within *max gap*; a
  position predicted from the last *velocity window* boxes and a *height gate* only gate it)
  and gives every track one size (median of its highest-score boxes); moving objects' boxes
  are never moved, turned, filled or interpolated, and tracks shorter than *min frames* or
  without a box above the track peak score are dropped. *Static objects* (chosen classes,
  pedestrians off by default): the pieces of an object that stands still are joined into one
  track (nearest within the *link radius*, no shared frame, optional *link window*) when all
  its boxes stay within the *spread* and *speed* limits and number at least *min boxes*; the
  track is set static, *pinned* to one map pose (as *Pin and fill* does) and *filled* into the
  frames within the *fill window* of a detection where it has *fill min points* LiDAR returns
  and no other box. *Keep Studio edits*: tracks edited or accepted in the Studio are copied
  unchanged and the detections they cover are left out; detections deleted in the Studio stay
  deleted. With *only objects ahead* no written box (fixed size, pinned, filled or kept) lies
  entirely behind the sensor. The result is staged as `versions/<time>_tracking` (with its
  tracklist CSV), not shown; *Publish* zips the active version chain, `scene.json` and Studio history
  (`scenes/<scene>/backups/<time>_before_<version>.zip`), moves the history to
  `history/archive/<time>_before_<version>/` and makes the result the active version. A camera
  review only applies to the version it analysed.
- **Object-level editing**: one track ID is one object. Class and size always apply to every
  frame of the track; position and heading apply to the current frame, unless the object is
  static. Gizmo, three-view drag handles, keyboard nudges, fit-to-points, auto-yaw.
- **Static objects**: a static object has one map pose and a box in every frame where it is
  within 60 m and ahead of the sensor (a corner at x > 0) with at least 3 returns inside
  (`set_static` with fill frames; frames other tracks hold are listed for merging instead).
  Per object: *Pin and fill* in the object detail (median
  position, most common heading); for all static objects: Automation → *Static objects*
  (preview first, one undoable action; `POST /studio/{sid}/static/plan` is read-only).
- **Two ports / monitors**: `studio` (:3400, view layout) and `studio-edit` (:3401, edit layout)
  serve the same app; every window on any port joins a relay in the API (`/studio/sync`,
  WebSocket), so frame, playback, open object, unsaved changes, issues and settings stay in
  sync. Playback only advances when every window shows the frame (LiDAR and camera; a window
  that does not answer is waited for 700 ms). Each port / window keeps its own layout; the
  defaults come from `STUDIO_NAME` / `STUDIO_PRESET` / `STUDIO_PEERS` in `docker-compose.yml`.
  The "Windows" menu opens the other port (on the other monitor when Chrome's window-management
  permission is granted) or more windows on this port (`?win=<name>&preset=...`). `?sync=off`
  opens a standalone window that neither follows nor moves the others (demos, screenshots).
- **Playback**: camera frames and SAM3 mask outlines (polygons, ~10 KB per frame, drawn in the
  browser) are fetched with the LiDAR frame and prefetched ahead, so LiDAR, camera and masks
  change together, also during playback.
- **Safety**: edits go to a child version (`edits` or camera review; parent versions never change); every
  action stores box-level before/after snapshots with undo/redo and refuses to overwrite
  newer edits.

- **Save feedback**: unsaved new boxes show ＋, unsaved edits ✎, saved manual boxes ✓ (`Ctrl+S` saves
  the open object, `Ctrl+Z` undoes). Autosave (status bar) saves an object's changes when another
  object is opened in edit mode.
- **Shared point colouring**: height / intensity / distance colouring is the same in 3D, BEV, camera overlay
  and three-view.
- **Bilingual UI**: Chinese / English toggle at the top right (`Ctrl+L`). New UI text must be added to
  `apps/studio/src/lib/i18n.ts` in both languages.

Press `?` in the app for shortcuts and `Ctrl+K` for the command palette. Hot-reload
development server: `docker compose --profile dev up -d studio-dev` (http://localhost:3402).

Useful development commands:

```bash
docker compose ps
docker compose logs --tail=120 api
docker compose logs --tail=120 worker-base
docker compose restart api
docker compose restart worker-base
```

## 2. TODO

- Implement and improve tracking workflows.
- Export annotations to fixed, documented formats.
- Refactor OpenPCDet weight and config profile options.
- Deploy camera tasks based on YOLO.
- Add camera semantic segmentation.
- Add camera object detection.
- Add camera object tracking.
- Add camera depth estimation.

## 3. System Components

### 3.1 Annotation Studio

The Studio is the browser-facing annotation interface under `apps/studio`, served by the
`studio` (:3400) and `studio-edit` (:3401) containers.

It is responsible for:

- Project and dataset selection
- LiDAR 3D / bird's-eye, camera (projected boxes, SAM3 masks, LiDAR overlay) and radar views
- The track list with problems from camera review and LiDAR track checks; view and edit mode
- Object-level 3D box editing (three-view editor, gizmo, keyboard), static objects, merges
- Detection, auto-labelling and tracking job controls
- Undoable history and synchronization of all open windows / ports

The Studio talks only to the API. It does not access datasets, model weights, or worker internals directly.

### 3.2 API

The API service is the orchestration backend under `services/api`.

It is responsible for:

- Dataset adapters and scene timelines
- Frame asset endpoints for LiDAR, camera, radar, and semantic layers
- Annotation storage and reload
- Job lifecycle management
- Progress updates and WebSocket status messages
- Dispatching model and tracking work to `worker-base`

Dataset definitions are code-based. New datasets are added as plugins under `services/datasets/<dataset_id>`; YAML dataset presets are no longer used.

### 3.3 Worker-Base

The Worker Base service is the shared algorithm runtime under `services/workers/base`.

It is responsible for:

- OpenPCDet 3D object detection
- YOLO image inference foundations
- Worker-side tracking algorithms
- GPU-dependent model execution
- Algorithm provider registration behind one worker container

Current provider layout:

```text
services/workers/base/worker_base   Shared worker HTTP entrypoint
services/workers/base/openpcdet     OpenPCDet provider and model profiles
services/workers/base/yolo          YOLO provider foundation
services/workers/base/tracking      Tracking provider
services/datasets                   Dataset loaders and dataset-specific model configs
```

The API sends requests to `worker-base` through `WORKER_URL`. The worker returns serialized model or tracking results, and the API decides how to write them back into the active annotation set.
