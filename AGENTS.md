
## Working Agreement

## Project Overview

## How to Test

## Coding style

- UI text must be bilingual (zh + en). In `apps/studio` add every string to `src/lib/i18n.ts` and use `t()` / `useT()`; backend text shown in the UI (suggestion labels, history labels) is returned as `{zh, en}`.
- Studio windows (both ports, :3400 and :3401, and extra windows) stay in sync through `SHARED` in `apps/studio/src/store.ts` and the API relay `/studio/sync`: new store state that users see or change must be listed there and be JSON-serialisable. Server writes go through actions (never store subscriptions) and call `afterWrite`, so they run once and the other windows reload.
- Studio panels show titles, labels and values only: no explanatory sentences, hint lines, help paragraphs or empty-state prose (results as compact chips or numbers; icon-only buttons may keep a short name or shortcut as tooltip).
- Studio has a view mode and an edit mode: every store action that changes annotations or decisions must go through `canEdit()` in `apps/studio/src/store.ts` (view mode refuses it), and edit controls are disabled in view mode.
