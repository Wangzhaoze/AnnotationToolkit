# Vendored third-party code

These folders are **our maintained versions** of other projects. We do not track upstream: fixes and
changes are made here and recorded in this repository's git history. Only source code is kept (no demos,
notebooks, sample media or compiled files); CUDA extensions are compiled by the worker image build.
Model weights are not here: they are assets (`assets/manifest.json`, `python tools/atk.py assets pull`).

| Folder | Based on | License | Our changes |
|---|---|---|---|
| `openpcdet/` | [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) (`pcdet/`, `tools/`) | Apache-2.0 | `app/` (FastAPI inference service, model profiles, RaDelft preprocessing, VoxelNeXt support), `infer.py`, `any2bin.py` |
| `WildDet3D/` | [WildDet3D](https://github.com/allenai/WildDet3D) | SAM License | `infer.py` (inference engine used by the worker), `lingbot_model_config*.json` |
| `WildDet3D/third_party/sam3/` | [sam3_for_wilddet3d](https://github.com/weikaih04/sam3_for_wilddet3d) (Meta SAM 3) | SAM License | none; also used by `yolo/sam3_text.py` |
| `WildDet3D/third_party/lingbot_depth/` | [lingbot-depth](https://github.com/Robbyant/lingbot-depth) | see its LICENSE | none |

`WildDet3D/wilddet3d/data/` and `WildDet3D/third_party/sam3/sam3/train/data/` are source packages, not data. An
unanchored `data/` rule in `WildDet3D/.gitignore` had kept them out of git (WildDet3D and SAM3 could not import); they were
restored on 2026-12-14 from allenai/WildDet3D@1b8aa52b6ff3 and weikaih04/sam3_for_wilddet3d@159490bb1310 and the rule is
now `/data/`.

The worker finds them through `PYTHONPATH` (`…/workers/base/vendor`) and the environment variables
`OPENPCDET_SOURCE_ROOT` and `WILDDET3D_SOURCE_ROOT` set in `services/workers/base/Dockerfile`.
