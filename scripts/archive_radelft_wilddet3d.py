"""Archive the isolated camera experiment without changing tracking labels."""
from pathlib import Path
import json
from datetime import datetime,timezone
from manage_annotation_v1 import copy_tree,copy_file,refresh_code,save,sha

ROOT=Path(__file__).resolve().parents[1];TARGET=Path('D:/Datasets/RaDelft/annotation_v1')
OUT=ROOT/'reports/radelft_scene6_v4/wilddet3d_0663';SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a'


def main():
    load=lambda p:json.loads(p.read_text(encoding='utf-8'))
    report=load(OUT/'projection_results.json');verify=load(OUT/'service_verification.json')
    assert verify['deployed_worker_endpoint_verified']
    pointer=load(TARGET/'annotations'/SID/'active_layer.json')
    previous=load(TARGET/'manifests/lidar_tracking_v1.json')
    assert pointer['run_id']==previous['active_run']
    paths=[f'annotations/{SID}/tracking_runs/{pointer["run_id"]}/frames/{i:06d}.json' for i in [662,663]]
    old={row['path']:row['sha256'] for row in previous['files']}
    unchanged={p:sha(TARGET/p)==old[p] for p in paths};assert all(unchanged.values()),unchanged
    save(OUT/'archive_validation.json',dict(active_tracking_run=pointer['run_id'],tracked_frames_unchanged=unchanged,
        worker_geometry_tests_passed=3,api_tests_passed=11,tracking_tests_passed=11,
        camera_only=True,manual_3d_adjustment=False,browser_preview='Local file URL preview blocked; static images inspected and HTML packaged without a browser bypass.'))
    refresh_code()
    delivery=TARGET/'experiments/Scene6/wilddet3d_000663';copy_tree(OUT,delivery)
    for name in ['radelft_wilddet3d_probe.py','review_radelft_wilddet3d.py','review_radelft_wilddet3d_frame662.py','verify_radelft_wilddet3d_service.py','archive_radelft_wilddet3d.py']:
        copy_file(ROOT/'scripts'/name,delivery/'reproduce'/name)
    entry=TARGET/'index.html';text=entry.read_text(encoding='utf-8')
    if 'id="wilddet3d-663"' not in text:
        text=text.replace('</h1>','</h1><div class="card" id="wilddet3d-663"><h2>单帧相机试验：WildDet3D白色厢式货车</h2><p>整图文字提示已检出底层663帧右侧车辆；保留原始单目3D预测，并映射到相机和LiDAR中审核深度偏差。界面663帧对应底层662，单独记录帧号与提示模式。</p><p><a href="experiments/Scene6/wilddet3d_000663/index.html">相机对比、LiDAR可旋转3D视图与原始推理结果</a></p></div>',1)
        entry.write_text(text,encoding='utf-8')
    files=[p for p in delivery.rglob('*') if p.is_file()]
    code_paths=['services/workers/base/WildDet3D/infer.py','services/workers/base/WildDet3D/wilddet3d/inference.py',
        'services/workers/base/WildDet3D/lingbot_model_config.json','services/workers/base/WildDet3D/test_geometry.py',
        'services/api/app/services/job_manager.py','services/api/app/models.py','services/api/tests/test_camera_3d_calibration.py']
    files.extend(TARGET/'code/RadarAnnotationToolkit'/p for p in code_paths);files.append(entry)
    save(TARGET/'manifests/wilddet3d_000663.json',dict(updated_at_utc=datetime.now(timezone.utc).isoformat(),metrics=report['metrics'],
        service_verification=verify,files=[dict(path=p.relative_to(TARGET).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in files],
        original_tracking_annotation_layer_preserved=True))
    print(json.dumps(dict(report=str(delivery/'index.html'),files_hashed=len(files),tracking_annotations_unchanged=True)),flush=True)


if __name__=='__main__':main()
