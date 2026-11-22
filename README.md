# <div align="center">**Radar Annotation Toolkit**</div>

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
Radar Annotation Toolkit is a web-based annotation and automation workspace for multi-sensor perception data. It currently focuses on LiDAR-centric 3D bounding box annotation, model-assisted 3D object detection, and worker-side tracking.


## GUI Overview
![Radar Annotation Toolkit UI](docs/images/Screenshot_2026-04-28_155513.png)


## 1. Build And Launch

### 1.1 Requirements

- Docker and Docker Compose
- NVIDIA GPU with Docker GPU runtime
- Prepared dataset folders mounted from the host machine
- Optional HTTP/HTTPS proxy environment variables if Docker builds need network access


### 1.2 Build Images

```bash
docker compose build
```

To rebuild only one service:

```bash
docker compose build api
docker compose build web
docker compose build worker-base
```

### 1.3 Start Services

```bash
docker compose up -d
```

If your checkpoints live somewhere else, override `WORKER_CKPT_ROOT` in your shell environment before running `docker compose up -d`.

Open the toolkit:

- Annotation Studio (new review/editing UI), two synchronized ports: http://localhost:3400 (view: 3D / BEV /
  camera) and http://localhost:3401 (edit: queue / track / three-view / inspector)
- Web UI (original, kept as backup): http://localhost:3300
- API: http://localhost:8000
- Worker Base: http://localhost:8010

### RaDelft Scene6 v4

The RaDelft plugin includes the accepted Scene6 v4 calibration and its matching
scan-motion cache under `services/datasets/radelft/calibration/Scene6`.
The dataset is mounted read-only; generated point clouds and radar previews are
stored under `storage/cache/radelft`. Radar previews are generated on demand by
default; set `RADELFT_RAMAP_PREPROCESS_ON_LOAD=1` to preprocess the full sequence.

The adapter preserves the v4 rectified intrinsics and static sensor matrices,
deskews organized LiDAR scans to their header time, and aligns box projection to
the matched camera timestamp. Both model inference and display use that corrected
point geometry. No additional hand-tuned rotations are applied. Existing annotations
made under older calibration/point timing have a different sequence identity.

For a reproducible example, load RaDelft / Scene6 and inspect LiDAR index 610
(the timeline shows frame 611 because it counts from one). The sample project is
`storage/projects/RaDelft-Scene6-v4`; exported results are in
`reports/radelft_scene6_v4`. Run `python scripts/radelft_v4_demo.py --frame 610`
after opening/loading the sequence to reproduce the real PV-RCNN inference and
camera overlay. Detections are proposals, not reviewed ground truth.

Adapter geometry tests run without GPU:

```bash
docker compose run --rm --no-deps api python -m unittest discover -s tests -v
```

The current complete Scene6 baseline is managed in
`D:/Datasets/RaDelft/annotation_v1` (open its `index.html`). This directory is the
editable Toolbox project, with all 2793 frame records, frozen exports, accepted
calibration, navigation audit, code snapshots, installed weights and derived
point caches. `start_toolbox.ps1` starts its archived code and opens the project.
The active deployment mounts that directory's calibration and checkpoints;
`TOOLBOX_STATE_ROOT` stores runtime state within the bundle. Raw Scene6 remains
read-only at its existing location. PV-RCNN proposals use score >=0.3 and the
frontal KITTI input ROI x=[0,70.4], y=[-40,40], z=[-3,1] metres. They are unreviewed
and have no persistent track IDs; frame coverage does not imply 360-degree labels.

Scene6 now also has a separate LiDAR-only offline tracking layer. The tracker
adapts CamLabel3D's class-wise assignment, tracklet joining and offline trajectory
smoothing to full-SE3 LiDAR map poses. It accepts original detections strictly
above score 0.5, uses robust fixed track dimensions, and validates interpolation
and past/future propagation against the actual LiDAR points. Its fixed scene map
preserves vertical motion and is not surveyed geodetic ground truth.

Open `annotation_v1/tracking/Scene6/lidar_only_v1/index.html` for the full-scene
comparison video, track summary, provenance and validation. In Show, use
**3D annotation layer** to switch between the current tracked annotations and
original detections. Track colors are stable; S/D/? means static/dynamic/uncertain,
and starred/dashed camera boxes are generated fills. Tracking publishes a complete
new layer through `active_layer.json`; raw frame JSON remains intact. Manual box
edits are saved to the active layer and protected from the next automatic run.
Use the full scene for scene-wide identities; partial runs have a separate ID
namespace and need identity review at their range boundaries.

### Annotation Studio

`apps/studio` is a new frontend for fast hybrid annotation review (React + TypeScript +
three.js, dockable panels). It talks to the same API through `/api` (nginx in the `studio`
container) and adds `/studio/*` endpoints in `services/api/app/routers/studio.py`.

- **Problem queue**: camera-review issues grouped per track / missing-object group, plus
  LiDAR-only consistency checks (short tracks, unsupported fills, heading flips, fragmented
  tracks, class flicker), ranked by priority with frame ranges.
- **Synchronized views**: LiDAR 3D (perspective / BEV / chase), camera with projected boxes,
  SAM3 masks and LiDAR overlay, radar, box three-view editor, whole-sequence timeline heatmap.
- **Fix suggestions** (optional, on request in the inspector): geometry refits, class changes,
  track extension, keyframe+interpolation for repeated missing objects, with camera metrics
  before/after.
- **Object-level editing**: one track ID is one object. Class and size always apply to every
  frame of the track; position and heading apply to the current frame, unless the object is set
  static, which pins one map-frame pose for all frames (`set_static` / `set_motion` track ops) and
  fills the box into every frame where the object is within 60 m with returns inside the box
  (`POST /studio/{sid}/tracks/{tid}/static-span`, read-only preview; frames other tracks hold are
  listed for merging instead).
  Gizmo, three-view drag handles, keyboard nudges, fit-to-points, auto-yaw, range
  interpolate/accept/delete, merge, detector proposals for the current frame.
- **Issue focus**: clicking a queue item opens its object in every view and the track panel;
  other boxes fade (`H`). A missing object gets a white editable box. ✓ on the box (`Enter`)
  saves the object's changes in every frame (or confirms an unchanged box); the issue's
  "Issue done" button then lights up and closes the issue, which stays in the queue marked
  resolved. ✗ (`Ctrl+Backspace`) drops unsaved changes and undoes what was saved since the
  object was opened. The top bar "Resolved" (`Ctrl+Enter`) resolves and moves to the next case.
- **Two ports / monitors**: `studio` (:3400, view layout) and `studio-edit` (:3401, edit layout)
  serve the same app; every window on any port joins a relay in the API (`/studio/sync`,
  WebSocket), so frame, playback, open object, unsaved changes, issues and settings stay in
  sync. Playback only advances when every window shows the frame (LiDAR and camera; a window
  that does not answer is waited for 700 ms). Each port / window keeps its own layout; the
  defaults come from `STUDIO_NAME` / `STUDIO_PRESET` / `STUDIO_PEERS` in `docker-compose.yml`.
  The "Windows" menu opens the other port (on the other monitor when Chrome's window-management
  permission is granted) or more windows on this port (`?win=<name>&preset=...`).
- **Playback**: camera frames are fetched and decoded together with the LiDAR frame and
  prefetched ahead, so both views change together; SAM3 masks are shown only while paused.
- **Safety**: edits go to the camera-review child layer (parent layers never change); every
  action stores box-level before/after snapshots with undo/redo and refuses to overwrite
  newer edits.

- **Save feedback**: unsaved new boxes show ＋, unsaved edits ✎, saved manual boxes ✓. Save / undo are
  also in the top bar, a floating bar in the 3D view and the inspector (`Ctrl+S` saves without closing
  issues, `Ctrl+Z`). Autosave (status bar) saves an object's changes when another object is opened.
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

### 3.1 Web

The Web service is the browser-facing annotation interface under `apps/web`.

It is responsible for:

- Dataset and scene selection
- LiDAR point cloud visualization
- Camera and radar preview panels
- Manual 3D bounding box editing
- Auto-label task controls
- Tracking task controls
- Annotation filtering, layer switching, and interactive review

The Web service talks only to the API. It does not access datasets, model weights, or worker internals directly.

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
