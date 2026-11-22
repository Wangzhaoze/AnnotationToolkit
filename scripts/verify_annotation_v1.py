"""Check the migrated live project; seal its initial contents after report creation."""
from pathlib import Path
import argparse, hashlib, json, subprocess, urllib.request
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path('D:/Datasets/RaDelft/annotation_v1')
SID = '74a46371-f4dd-53d5-b3dd-ab8f6949477a'
CAL_SHA = 'ebb3a5f1d20fd79d229f179ad59cf0cbe0ba38b223c74023d86deb954cf303dd'


def load(path): return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def command(args):
    return subprocess.check_output(args, cwd=ROOT, text=True, encoding='utf-8').strip()


def api(path):
    with urllib.request.urlopen('http://127.0.0.1:8000'+path, timeout=90) as response:
        return json.load(response)


def verify():
    project = api('/projects/current')['project']
    assert project['project']['root_path'] == '/annotation-v1'
    assert project['current_sequence_id'] == SID
    assert project['sequences'][0]['total_frames'] == 2793
    rows = []
    for i in [0, 9, 408, 610, 1600, 1800, 2000, 2463, 2792]:
        frame = api(f'/sequences/{SID}/frames/{i}')
        sequence_root=TARGET/'annotations'/SID
        pointer=sequence_root/'active_layer.json'
        disk_path=sequence_root/'frames'/f'{i:06d}.json'
        layer=load(pointer)['run_id'] if pointer.exists() else None
        visited=set()
        while layer and layer not in visited:
            visited.add(layer);run=sequence_root/'tracking_runs'/layer
            if (run/'frames'/f'{i:06d}.json').is_file():disk_path=run/'frames'/f'{i:06d}.json';break
            layer=load(run/'run.json').get('parent_layer')
        disk = load(disk_path)
        assert frame['annotations'] == disk['annotations']
        assert frame['calibration']['calibration_sha256'] == CAL_SHA
        assert frame['calibration']['motion_alignment']['per_point_deskew']
        assert frame['calibration']['world_pose_available'] is False
        rows.append(dict(frame_index=i, boxes=len(frame['annotations']), disk_equals_api=True,
                         calibration_sha256=frame['calibration']['calibration_sha256']))
    profiles = api('/jobs/auto-label/models?sequence_id='+SID)['profiles']
    primary = next(p for p in profiles if p['id'] == 'openpcdet_radelft_pv_rcnn_kitti')
    assert primary['is_available']
    mounts = {}
    for service in ['api', 'worker-base']:
        cid = command(['docker','compose','ps','-q',service])
        inspection = json.loads(command(['docker','inspect',cid]))[0]
        mounts[service] = [dict(source=m['Source'], destination=m['Destination'], writable=m['RW']) for m in inspection['Mounts']]
        calibration = next(m for m in mounts[service] if m['destination']=='/workspace/services/datasets/radelft/calibration')
        assert '/annotation_v1/calibration' in calibration['source'].replace('\\','/') and not calibration['writable']
        raw = next(m for m in mounts[service] if m['destination']=='/workspace-data/radelft')
        assert not raw['writable']
    model_mount = next(m for m in mounts['worker-base'] if m['destination']=='/workspace/services/workers/base/ckpts')
    assert '/annotation_v1/models/ckpts' in model_mount['source'].replace('\\','/') and not model_mount['writable']
    code = '''import json, numpy as np
from app.services.dataset_registry import DatasetRegistry
r=DatasetRegistry(); config=r.resolve_catalog_config('radelft','Scene6'); a=r.build_adapter(config)
rows=[]
for i in [0,610,2463,2792]:
 p=a.get_inference_pointcloud_path(i); assert p.startswith('/annotation-v1/cache/radelft/')
 x=np.load(p,allow_pickle=False); assert x.shape[1]==4 and np.isfinite(x).all()
 rows.append(dict(frame_index=i,path=p,points=len(x),shape=list(x.shape)))
print(json.dumps(dict(sequence_id=r.sequence_id_for_config(config),calibration_path=str(a.alignment.path),cache_inputs=rows)))'''
    point_checks=json.loads(command(['docker','compose','exec','-T','api','python','-c',code]))
    assert point_checks['sequence_id']==SID
    cache_count=len(list((TARGET/'cache/radelft/Scene6/points').rglob('*.npy')))
    assert cache_count==2793,cache_count
    job=api('/jobs/ce7877fb-e5d0-4c25-bd7f-5167920f768b')
    assert job['status']=='completed' and job['processed_frames']==2793
    result=dict(verified_at_utc=datetime.now(timezone.utc).isoformat(),project_root='/annotation-v1',
                project_name=project['project']['name'],sequence_id=SID,total_frames=2793,
                calibration_sha256=CAL_SHA,sampled_frames=rows,container_mounts=mounts,
                inference_inputs=point_checks,full_point_cache_frames=cache_count,
                model_profiles=[{k:p[k] for k in ['id','is_available','task']} for p in profiles],
                full_detection_job=job)
    save(TARGET/'manifests/runtime_verification.json',result)
    print(json.dumps(dict(project_root=result['project_root'],cache_frames=cache_count,
                         sampled_frames=len(rows),primary_model_available=True)),flush=True)


def seal():
    coverage=load(TARGET/'annotations/Scene6_index.json')
    assert coverage['completed_frames']==2793
    assert load(TARGET/'manifests/runtime_verification.json')['project_root']=='/annotation-v1'
    assert (TARGET/'index.html').is_file() and (TARGET/'README.zh-CN.md').is_file()
    records=[]; total=0
    for path in sorted(TARGET.rglob('*')):
        if not path.is_file(): continue
        relative=path.relative_to(TARGET).as_posix()
        if relative in ['manifests/initial_sha256.json','manifests/RELEASE.json']: continue
        if any(p in path.parts for p in ['__pycache__','.git']): continue
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
        size=path.stat().st_size;total+=size
        records.append(dict(path=relative,bytes=size,sha256=digest.hexdigest()))
    stamp=datetime.now(timezone.utc).isoformat()
    save(TARGET/'manifests/initial_sha256.json',dict(created_at_utc=stamp,files=records,
         policy='Initial snapshot only: later manual annotations, runtime state and cache edits legitimately change these hashes. Raw Scene6 is referenced, not copied or hashed.'))
    save(TARGET/'manifests/RELEASE.json',dict(version='annotation_v1',created_at_utc=stamp,
         status='all_downloaded_frames_detected_and_navigation_audited',scenes=['Scene6'],
         files_hashed=len(records),bytes_hashed=total,coverage=coverage,
         calibration_sha256=CAL_SHA,annotation_review_status='automatic_unreviewed',
         track_ids_assigned=0,detector_scope='Frontal KITTI input ROI: x [0,70.4], y [-40,40], z [-3,1] m.',
         odometry='Quality audit only; no corrected 6DoF world poses or diagnostic alignment deployed.',
         code_snapshot='code/RadarAnnotationToolkit',launcher='start_toolbox.ps1'))
    print(json.dumps(dict(files_hashed=len(records),GB_hashed=total/1e9,
                         boxes=coverage['total_boxes'],zero_detection_frames=len(coverage['zero_detection_frames']))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['verify','seal']);args=parser.parse_args()
    verify() if args.stage=='verify' else seal()
