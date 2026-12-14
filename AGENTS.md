
## Working Agreement

## Project Overview

AnnotationToolkit: Annotation Studio (`apps/studio`), FastAPI backend (`services/api`), dataset plugins
(`services/datasets`) and a GPU inference worker (`services/workers/base`, vendored OpenPCDet/WildDet3D in
`vendor/`). Workflow: clone, `python tools/atk.py init / assets pull / build / up`.

## Repository Rules

- Git holds source code and small configuration only. Model weights are assets: register them with
  `python tools/atk.py assets add`, upload with `assets push`, and commit `assets/manifest.json`; never commit
  weight files, compiled outputs (`*.so`, build dirs), datasets, annotation projects, `local/` or `.env`.
  `python tools/atk.py check` (the pre-commit hook) enforces this.
- Vendored code in `services/workers/base/vendor/` is ours to maintain: keep it source-only.
- Paths of an annotation project come from `services/api/app/services/project_layout.py` only.

## How to Test

- API: `docker compose run --rm --no-deps api python -m unittest discover -s tests`
- Tools (host Python, no Docker): `python -m unittest discover -s tools/tests`
- Repository rules: `python tools/atk.py check`

## Coding style

- UI text must be bilingual (zh + en). In `apps/studio` add every string to `src/lib/i18n.ts` and use `t()` / `useT()`; backend text shown in the UI (suggestion labels, history labels) is returned as `{zh, en}`.
- Studio windows (both ports, :3400 and :3401, and extra windows) stay in sync through `SHARED` in `apps/studio/src/store.ts` and the API relay `/studio/sync`: new store state that users see or change must be listed there and be JSON-serialisable. Server writes go through actions (never store subscriptions) and call `afterWrite`, so they run once and the other windows reload.
- Studio panels show titles, labels and values only: no explanatory sentences, hint lines, help paragraphs or empty-state prose (results as compact chips or numbers; icon-only buttons may keep a short name or shortcut as tooltip).
- Studio has a view mode and an edit mode: every store action that changes annotations or decisions must go through `canEdit()` in `apps/studio/src/store.ts` (view mode refuses it), and edit controls are disabled in view mode.
