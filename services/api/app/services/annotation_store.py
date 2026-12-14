#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Time    : 2026-04-15
# @Author  : Zhaoze Wang
# @Site    : https://github.com/Wangzhaoze/RadarAnnotationToolkit
# @File    : services/api/app/services/annotation_store.py
# @IDE     : vscode

from __future__ import annotations

import json
import base64
import os
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from app.models import Box2DAnnotation, Box3D, CreateAnnotationRequest, SequenceSummary, UpdateAnnotationRequest
from app.services.project_layout import ProjectLayout, SceneLayout, check_name, now_iso, read_json, write_json
from app.utils import ensure_parent


class AnnotationStore:
    """Per-frame annotations of the open project, organised in versions (see ``project_layout``).

    ``root`` is the project folder. Each scene keeps ``scenes/<scene>/scene.json`` with the
    active version; a version shows its own frames and, for frames it does not contain, those of
    its ``parent`` (recursively). Writes go to the active version.
    """

    def __init__(self, root: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, OrderedDict[int, list[Box3D]]] = {}
        self._known_frames: dict[str, set[int]] = {}
        self._detection_completed_frames: dict[str, set[int]] = {}
        self._max_cached_frames = 12
        self._active_layers = {}
        self._scenes: dict[str, SceneLayout] = {}
        self.listeners = []

    def notify_write(self, sequence_id: str | None, frame_index: int | None = None) -> None:
        """Tell indexes that a frame (or, with None, everything) changed."""
        for listener in list(self.listeners):
            listener(sequence_id, frame_index)

    def set_root(self, root: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache.clear()
        self._known_frames.clear()
        self._detection_completed_frames.clear()
        self._active_layers.clear()
        self._scenes.clear()
        self.notify_write(None)

    @property
    def project_root(self) -> Path:
        return self.root

    @property
    def layout(self) -> ProjectLayout:
        return ProjectLayout(self.root)

    # ------------------------------------------------------------- scenes
    def scene(self, sequence_id: str) -> SceneLayout:
        """The scene folder of a sequence: registered by ``initialize_sequence``, else found by its scene.json."""
        scene = self._scenes.get(sequence_id)
        if scene is None:
            check_name(sequence_id, 'sequence id')
            scenes = self.root / 'scenes'
            for path in sorted(scenes.glob('*/scene.json')) if scenes.is_dir() else []:
                if (read_json(path, {}) or {}).get('sequence_id') == sequence_id:
                    scene = SceneLayout(self.root, path.parent.name); break
            else:
                scene = SceneLayout(self.root, sequence_id)
            self._scenes[sequence_id] = scene
        return scene

    def _register_scene(self, summary: SequenceSummary) -> SceneLayout:
        name = check_name(summary.name or summary.id, 'scene')
        scene = SceneLayout(self.root, name)
        owner = scene.read_scene().get('sequence_id')
        if owner and owner != summary.id:
            # Same scene name, other sequence (other dataset or calibration): keep the data apart.
            scene = SceneLayout(self.root, f'{name}__{summary.id[:8]}')
        self._scenes[summary.id] = scene
        return scene

    def _sequence_root(self, sequence_id: str) -> Path:
        return self.scene(sequence_id).root

    # ----------------------------------------------------------- versions
    def active_version(self, sequence_id: str) -> str | None:
        return self._active_layer(sequence_id)

    def _active_layer(self, sequence_id: str):
        if sequence_id not in self._active_layers:
            self._active_layers[sequence_id] = self.scene(sequence_id).read_scene().get('active_version')
        return self._active_layers[sequence_id]

    def set_active_version(self, sequence_id: str, version: str, *, previous: str | None = None) -> None:
        """Point scene.json at ``version`` (and ``previous`` when given) and drop cached frames."""
        fields = dict(active_version=version)
        if previous is not None:
            fields['previous_version'] = previous
        self.scene(sequence_id).update_scene(**fields)
        self._active_layers[sequence_id] = version
        self._cache.pop(sequence_id, None)

    def create_version(self, sequence_id: str, kind: str, *, parent: str | None, status: str = 'staging', **info) -> str:
        scene = self.scene(sequence_id); vid = scene.new_version_id(kind)
        scene.frames_dir(vid).mkdir(parents=True, exist_ok=False)
        scene.write_version(vid, dict(kind=kind, status=status, created=now_iso(), parent=parent, **info))
        return vid

    def _base_version(self, sequence_id: str) -> str | None:
        return self.scene(sequence_id).read_scene().get('base_version')

    def _frame_path(self, sequence_id: str, frame_index: int) -> Path:
        scene = self.scene(sequence_id)
        chain = scene.chain(self._active_layer(sequence_id))
        for vid in chain:
            candidate = scene.frame_file(vid, frame_index)
            if candidate.is_file():
                return candidate
        return scene.frame_file(chain[0], frame_index) if chain else scene.root / 'frames' / f'{frame_index:06d}.json'

    def _write_frame_path(self, sequence_id: str, frame_index: int) -> Path:
        active = self._active_layer(sequence_id) or self._ensure_base_version(sequence_id)
        return self.scene(sequence_id).frame_file(active, frame_index)

    def _ensure_base_version(self, sequence_id: str) -> str:
        """The scene's first version (``<time>_base``), made active when the scene has none."""
        scene = self.scene(sequence_id); base = self._base_version(sequence_id)
        if not base or not scene.has_version(base):
            base = self.create_version(sequence_id, 'base', parent=None, status='complete', method='manual_and_detection')
            scene.update_scene(base_version=base)
        if not self._active_layer(sequence_id):
            self.set_active_version(sequence_id, base)
        return base

    def get_detection_source_annotations(self, sequence_id: str, frame_index: int) -> list[Box3D]:
        source = self.scene(sequence_id).read_scene().get('detection_source')
        if source:
            project = self.root.resolve(); directory = (project / source['path']).resolve()
            if not directory.is_relative_to(project):
                raise ValueError('Detection source must stay inside project')
            path = directory / f'{frame_index:06d}.json'
            return [Box3D.model_validate(a) for a in json.loads(path.read_text(encoding='utf-8'))['annotations']] if path.is_file() else []
        return self.get_legacy_detection_annotations(sequence_id, frame_index)

    def get_legacy_detection_annotations(self, sequence_id: str, frame_index: int) -> list[Box3D]:
        """Boxes of the scene's base version (its first annotations)."""
        base = self._base_version(sequence_id)
        path = self.scene(sequence_id).frame_file(base, frame_index) if base else None
        return [Box3D.model_validate(a) for a in json.loads(path.read_text(encoding='utf-8'))['annotations']] if path and path.is_file() else []

    def get_previous_tracking_annotations(self, sequence_id: str, frame_index: int) -> list[Box3D]:
        scene = self.scene(sequence_id); previous = scene.read_scene().get('previous_version')
        for vid in scene.chain(previous):
            path = scene.frame_file(vid, frame_index)
            if path.is_file():
                return [Box3D.model_validate(a) for a in json.loads(path.read_text(encoding='utf-8'))['annotations']]
        return []

    def begin_tracking_run(self, sequence_id: str, job_id: str, config: dict, kind: str = 'lidar-tracking') -> str:
        """Staging version for a tracking job; resuming the same job reuses its version. Returns the version id."""
        scene = self.scene(sequence_id)
        for vid in scene.list_versions():
            info = scene.read_version(vid)
            if info.get('job_id') == job_id:
                if info.get('status') != 'staging' or info.get('config') != config:
                    raise ValueError('Refusing to overwrite a completed or different tracking run')
                return vid
        return self.create_version(sequence_id, kind, parent=self._active_layer(sequence_id), job_id=job_id, config=config)

    def write_tracking_frame(self, sequence_id: str, run_id: str, frame_index: int, annotations: list[Box3D]) -> None:
        original = self._read_frame_payload(sequence_id, frame_index) or {}
        payload = dict(original, sequence_id=sequence_id, frame_index=frame_index,
                       annotations=[a.model_dump(mode='json') for a in annotations],
                       meta=dict(original.get('meta') or {}, tracking_run_id=run_id, tracking_method='lidar_only'))
        path = self.scene(sequence_id).frame_file(run_id, frame_index)
        path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')

    def activate_tracking_run(self, sequence_id: str, run_id: str, report: dict, expected_frames: int) -> None:
        scene = self.scene(sequence_id)
        if len(list(scene.frames_dir(run_id).glob('*.json'))) != expected_frames:
            raise ValueError('Tracking layer incomplete; refusing activation')
        write_json(scene.report_file(run_id), report)
        scene.update_version(run_id, status='complete', activated=now_iso())
        self.set_active_version(sequence_id, run_id)
        self.notify_write(sequence_id)

    def initialize_sequence(self, summary: SequenceSummary) -> None:
        scene = self._register_scene(summary)
        self._active_layers.pop(summary.id, None)
        self._cache.setdefault(summary.id, OrderedDict())
        self._known_frames.setdefault(summary.id, set())
        if not scene.scene_file.is_file():
            self.save_sequence(summary)
        if not self._active_layer(summary.id):
            self._ensure_base_version(summary.id)
        self._index_sequence(summary.id)

    def _index_sequence(self, sequence_id: str) -> None:
        base = self._base_version(sequence_id)
        frame_dir = self.scene(sequence_id).frames_dir(base) if base else self._sequence_root(sequence_id) / "frames"
        known_frames: set[int] = set()
        detection_completed_frames: set[int] = set()
        if frame_dir.exists():
            for frame_file in frame_dir.glob("*.json"):
                try:
                    frame_index = int(frame_file.stem)
                except ValueError:
                    continue
                known_frames.add(frame_index)
                try:
                    payload = json.loads(frame_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                meta = payload.get("meta")
                if isinstance(meta, dict) and "detection_completed" in meta:
                    if meta["detection_completed"]:
                        detection_completed_frames.add(frame_index)
                else:
                    detection_completed_frames.add(frame_index)
        self._known_frames[sequence_id] = known_frames
        self._detection_completed_frames[sequence_id] = detection_completed_frames

    def get_annotations(self, sequence_id: str, frame_index: int) -> list[Box3D]:
        return list(self._read_frame(sequence_id, frame_index))

    def get_annotations_2d(self, sequence_id: str, frame_index: int) -> list[Box2DAnnotation]:
        payload = self._read_frame_payload(sequence_id, frame_index)
        if payload is None:
            return []
        return [Box2DAnnotation.model_validate(item) for item in payload.get("annotations_2d", [])]

    def has_annotations(self, sequence_id: str, frame_index: int) -> bool:
        return bool(self._read_frame(sequence_id, frame_index))

    def has_detection_record(self, sequence_id: str, frame_index: int) -> bool:
        indexed = self._detection_completed_frames.get(sequence_id)
        if indexed is not None:
            return frame_index in indexed
        payload = self._read_frame_payload(sequence_id, frame_index)
        if payload is None:
            return False
        meta = payload.get("meta")
        if isinstance(meta, dict) and "detection_completed" in meta:
            return bool(meta["detection_completed"])
        return True

    def detection_record_summary(self, sequence_id: str, start_frame: int, end_frame: int) -> tuple[int, int | None]:
        completed_frames = self._detection_completed_frames.get(sequence_id)
        if completed_frames is None:
            self._index_sequence(sequence_id)
            completed_frames = self._detection_completed_frames.get(sequence_id, set())
        recorded_frames = 0
        next_missing_frame = None
        for frame_index in range(start_frame, end_frame + 1):
            if frame_index in completed_frames:
                recorded_frames += 1
                continue
            if next_missing_frame is None:
                next_missing_frame = frame_index
        return recorded_frames, next_missing_frame

    def has_2d_detection_record(self, sequence_id: str, frame_index: int) -> bool:
        return self._has_meta_flag(sequence_id, frame_index, "yolo_2d_detection_completed")

    def has_2d_segmentation_record(self, sequence_id: str, frame_index: int) -> bool:
        return self._has_meta_flag(sequence_id, frame_index, "yolo_2d_segmentation_completed")

    def _camera_result_path(self,sequence_id,frame_index,model_id):
        if not model_id or Path(model_id).name!=model_id or model_id in ('.','..'):raise ValueError('Invalid camera model id')
        return self.scene(sequence_id).camera_inference/model_id/'frames'/f'{frame_index:06d}.json'

    def has_camera_inference_result(self,sequence_id,frame_index,model_id,inference_config):
        path=self._camera_result_path(sequence_id,frame_index,model_id)
        return path.is_file() and json.loads(path.read_text(encoding='utf-8')).get('inference_config')==inference_config

    def write_camera_inference_result(self,sequence_id,frame_index,model_id,result,inference_config):
        path=self._camera_result_path(sequence_id,frame_index,model_id);ensure_parent(path)
        payload=dict(result,inference_config=inference_config,model_id=model_id)
        if payload.get('semantic_label_png_base64'):
            label=path.parent.parent/'labels'/f'{frame_index:06d}.png';ensure_parent(label)
            label.write_bytes(base64.b64decode(payload['semantic_label_png_base64'],validate=True))
            payload['indexed_label_path']=label.relative_to(self.root).as_posix()
        temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(temporary,path)

    def _has_meta_flag(self, sequence_id: str, frame_index: int, key: str) -> bool:
        payload = self._read_frame_payload(sequence_id, frame_index)
        if payload is None:
            return False
        meta = payload.get("meta")
        return bool(meta.get(key)) if isinstance(meta, dict) else False

    def create_annotation(self, sequence_id: str, frame_index: int, payload: CreateAnnotationRequest) -> Box3D:
        annotation = Box3D(
            id=datetime.now(tz=timezone.utc).strftime("ann-%Y%m%d%H%M%S%f"),
            class_name=payload.class_name,
            score=payload.score,
            center=payload.center,
            size=payload.size,
            yaw=payload.yaw,
            source_model="manual",
            coord_frame="lidar",
        )
        annotations = self._read_frame(sequence_id, frame_index)
        annotations.append(annotation)
        self._write_frame(sequence_id, frame_index, annotations)
        return annotation

    def upsert_annotation(self, sequence_id: str, frame_index: int, annotation_id: str, payload: UpdateAnnotationRequest, tracking_pose=None) -> Box3D:
        annotations = self._read_frame(sequence_id, frame_index)
        for idx, annotation in enumerate(annotations):
            if annotation.id == annotation_id:
                updated = annotation.model_copy(update=dict(payload.model_dump(exclude_unset=True),source_model='manual',source_stage='manual',track_locked=True))
                if updated.world_frame:
                    updates=dict(world_velocity=None)
                    if tracking_pose is not None:
                        import numpy as np
                        from scipy.spatial.transform import Rotation
                        T=np.asarray(tracking_pose);p=np.array([updated.center.x,updated.center.y,updated.center.z])
                        position=T[:3,:3]@p+T[:3,3]
                        updates.update(world_center=type(updated.center)(**dict(zip('xyz',map(float,position)))),
                            world_rotation_xyzw=Rotation.from_matrix(T[:3,:3]@Rotation.from_euler('xyz',[updated.roll,updated.pitch,updated.yaw]).as_matrix()).as_quat().tolist())
                    else:updates.update(world_center=None,world_rotation_xyzw=None)
                    updated=updated.model_copy(update=updates)
                annotations[idx] = updated
                self._write_frame(sequence_id, frame_index, annotations)
                return updated
        raise KeyError(f"Annotation {annotation_id} not found")

    def replace_annotations(
        self,
        sequence_id: str,
        frame_index: int,
        annotations: list[Box3D],
        *,
        detection_completed: bool | None = None,
    ) -> None:
        self._write_frame(
            sequence_id,
            frame_index,
            annotations,
            detection_completed=detection_completed,
        )

    def replace_annotations_2d(
        self,
        sequence_id: str,
        frame_index: int,
        annotations_2d: list[Box2DAnnotation],
        *,
        detection_completed: bool | None = None,
    ) -> None:
        payload = self._read_frame_payload(sequence_id, frame_index) or {}
        annotations = [Box3D.model_validate(item) for item in payload.get("annotations", [])]
        meta = dict(payload.get("meta") or {})
        if detection_completed is not None:
            meta["yolo_2d_detection_completed"] = detection_completed
        self._write_frame_payload(
            sequence_id,
            frame_index,
            annotations=annotations,
            annotations_2d=annotations_2d,
            meta=meta,
        )

    def write_camera_semantic_mask(
        self,
        sequence_id: str,
        frame_index: int,
        camera_name: str,
        image_bytes: bytes,
    ) -> str:
        path = self.get_camera_semantic_path(sequence_id, frame_index, camera_name)
        ensure_parent(path)
        path.write_bytes(image_bytes)
        payload = self._read_frame_payload(sequence_id, frame_index) or {}
        annotations = [Box3D.model_validate(item) for item in payload.get("annotations", [])]
        annotations_2d = [Box2DAnnotation.model_validate(item) for item in payload.get("annotations_2d", [])]
        meta = dict(payload.get("meta") or {})
        meta["yolo_2d_segmentation_completed"] = True
        self._write_frame_payload(
            sequence_id,
            frame_index,
            annotations=annotations,
            annotations_2d=annotations_2d,
            meta=meta,
        )
        return str(path)

    def get_camera_semantic_path(self, sequence_id: str, frame_index: int, camera_name: str = "rgb") -> Path:
        return self.scene(sequence_id).camera_semantic / check_name(camera_name, 'camera') / f"{frame_index:06d}.png"

    def has_camera_semantic(self, sequence_id: str, frame_index: int, camera_name: str = "rgb") -> bool:
        return self.get_camera_semantic_path(sequence_id, frame_index, camera_name).exists()

    def delete_annotation(self, sequence_id: str, frame_index: int, annotation_id: str) -> None:
        current = self._read_frame(sequence_id, frame_index)
        annotations = [annotation for annotation in current if annotation.id != annotation_id]
        self._write_frame(sequence_id, frame_index, annotations)

    def _read_frame(self, sequence_id: str, frame_index: int) -> list[Box3D]:
        sequence_cache = self._cache.setdefault(sequence_id, OrderedDict())
        if frame_index in sequence_cache:
            annotations = sequence_cache.pop(frame_index)
            sequence_cache[frame_index] = annotations
            return list(annotations)
        payload = self._read_frame_payload(sequence_id, frame_index)
        if payload is None:
            return []
        annotations = [Box3D.model_validate(item) for item in payload.get("annotations", [])]
        self._remember_frame(sequence_id, frame_index, annotations)
        return list(annotations)

    def _read_frame_payload(self, sequence_id: str, frame_index: int) -> dict | None:
        path = self._frame_path(sequence_id, frame_index)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _remember_frame(self, sequence_id: str, frame_index: int, annotations: list[Box3D]) -> None:
        sequence_cache = self._cache.setdefault(sequence_id, OrderedDict())
        if frame_index in sequence_cache:
            sequence_cache.pop(frame_index)
        sequence_cache[frame_index] = list(annotations)
        while len(sequence_cache) > self._max_cached_frames:
            sequence_cache.popitem(last=False)

    def _write_frame(
        self,
        sequence_id: str,
        frame_index: int,
        annotations: list[Box3D],
        *,
        detection_completed: bool | None = None,
    ) -> None:
        path = self._frame_path(sequence_id, frame_index)
        existing_payload = self._read_frame_payload(sequence_id, frame_index)
        annotations_2d = [
            Box2DAnnotation.model_validate(item)
            for item in (existing_payload or {}).get("annotations_2d", [])
        ]
        existing_meta = (existing_payload or {}).get("meta")
        meta = dict(existing_meta) if isinstance(existing_meta, dict) else {}
        if detection_completed is None:
            existing_meta = existing_payload.get("meta") if isinstance(existing_payload, dict) else None
            if isinstance(existing_meta, dict) and "detection_completed" in existing_meta:
                detection_completed = bool(existing_meta["detection_completed"])
            elif existing_payload is not None:
                detection_completed = True
            else:
                detection_completed = False
        meta["detection_completed"] = detection_completed
        self._write_frame_payload(
            sequence_id,
            frame_index,
            annotations=annotations,
            annotations_2d=annotations_2d,
            meta=meta,
        )

    def _write_frame_payload(
        self,
        sequence_id: str,
        frame_index: int,
        *,
        annotations: list[Box3D],
        annotations_2d: list[Box2DAnnotation],
        meta: dict,
    ) -> None:
        path = self._write_frame_path(sequence_id, frame_index)
        ensure_parent(path)
        meta.setdefault("detection_completed", False)
        payload = {
            "frame_index": frame_index,
            "annotations": [annotation.model_dump() for annotation in annotations],
            "annotations_2d": [annotation.model_dump() for annotation in annotations_2d],
            "meta": meta,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._known_frames.setdefault(sequence_id, set()).add(frame_index)
        detection_completed_frames = self._detection_completed_frames.setdefault(sequence_id, set())
        if meta.get("detection_completed"):
            detection_completed_frames.add(frame_index)
        else:
            detection_completed_frames.discard(frame_index)
        self._remember_frame(sequence_id, frame_index, annotations)
        self.notify_write(sequence_id, frame_index)

    def save_sequence(self, summary: SequenceSummary) -> tuple[str, list[str]]:
        scene = self.scene(summary.id)
        self._index_sequence(summary.id)
        frame_paths = [str(self._frame_path(summary.id, frame_index)) for frame_index in sorted(self._known_frames.setdefault(summary.id, set()))]
        scene.update_scene(scene=scene.name, sequence_id=summary.id, sequence_name=summary.name, class_names=summary.class_names,
                           total_frames=summary.total_frames)
        return str(scene.scene_file), frame_paths
