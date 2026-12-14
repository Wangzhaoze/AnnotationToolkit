# Assets

Model weights are not stored in git. `manifest.json` lists each file (path, group, size, sha256, origin,
license); the files are in the private Hugging Face bucket `hf://buckets/wangzhaoze/AnnotationToolkit_Assets`
under the same paths, and `python tools/atk.py assets pull` downloads them into this folder
(or `ATK_ASSETS_ROOT`). The worker mounts `checkpoints/` read-only at `/workspace/services/workers/base/ckpts`.

| Group | Files | Origin | License |
|---|---|---|---|
| `lidar` | `checkpoints/openpcdet/*.pth` | OpenPCDet model zoo | Apache-2.0 |
| `pointnet` | `checkpoints/pointnet/*.pth` | trained for this project | internal |
| `camera` | `checkpoints/yolo/yolo26l.pt`, `yolo26l-seg.pt` | Ultralytics YOLO26 | AGPL-3.0 |
| `camera` | `checkpoints/yolo/sam3.pt` | Meta SAM 3 (`facebook/sam3`) | SAM License |
| `wilddet3d` | `checkpoints/wilddet3d/wilddet3d_alldata_all_prompt_v1.0.pt` | WildDet3D (`allenai/WildDet3D`) | SAM License |

SAM 3 and WildDet3D also have their upstream Hugging Face repository as `fallback` in the manifest
(used when the bucket is not reachable; SAM 3 needs its license accepted on Hugging Face).

Rules:
- Add weights with `assets add`, upload with `assets push`, and commit `manifest.json` with the code that uses them.
- Never replace a file in the bucket: give new weights a new name (e.g. `_v2`).
- Everything in this folder except `manifest.json` and this README is ignored by git.
