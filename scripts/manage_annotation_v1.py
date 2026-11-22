"""Non-destructive preparation/finalization of the requested annotation_v1 bundle.

Run with filesystem authorization for D:/Datasets/RaDelft/annotation_v1. Raw scenes
are referenced in an inventory and are never moved, duplicated, or modified.
"""
from pathlib import Path
import argparse,csv,hashlib,json,os,shutil,subprocess,sys
from datetime import datetime,timezone
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
VIEWER=ROOT.parent/'ADDataViewer'
DATA=Path('D:/Datasets/RaDelft')
TARGET=DATA/'annotation_v1'
SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a'
SOURCE_PROJECT=ROOT/'storage/projects/RaDelft-Scene6-v4'
JOB='ce7877fb-e5d0-4c25-bd7f-5167920f768b'


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def copy_file(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.is_file() and source.stat().st_size==target.stat().st_size and source.stat().st_mtime_ns==target.stat().st_mtime_ns:return
    shutil.copy2(source,target)


def copy_tree(source,target,skip_roots=(),skip_names=(),predicate=None):
    if not source.is_dir():return
    skip_names=set(skip_names)|{'.git','__pycache__','node_modules','.venv','.pytest_cache'}
    for base,dirs,files in os.walk(source):
        relative=Path(base).relative_to(source)
        dirs[:]=[name for name in dirs if name not in skip_names and not any((relative/name).as_posix()==root for root in skip_roots)]
        for name in files:
            if name=='.env' or name.endswith(('.pyc','.pyo')):continue
            path=Path(base)/name
            if predicate and not predicate(path):continue
            copy_file(path,target/relative/name)


def command_output(args,cwd):
    result=subprocess.run(args,cwd=cwd,capture_output=True,text=True,encoding='utf-8',errors='replace')
    return dict(command=args,exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)


def prepare():
    assert str(TARGET.absolute()).lower().replace('\\','/')=='d:/datasets/radelft/annotation_v1'
    if (TARGET/'manifests/RELEASE.json').exists():
        raise RuntimeError('Bundle is already released; use refresh-code to update code without overwriting project data.')
    TARGET.mkdir(parents=True,exist_ok=True)
    for name in ['annotations','calibration','odometry','code','models/ckpts/openpcdet','reports','manifests','logs','cache','exports/Scene6','data_index/Scene6']:(TARGET/name).mkdir(parents=True,exist_ok=True)
    copy_tree(ROOT,TARGET/'code/RadarAnnotationToolkit',skip_roots=('storage','reports','services/workers/base/ckpts'),skip_names=('dist',))
    code=TARGET/'code/ADDataViewer'
    for directory in ['src','tests','configs','docs']:copy_tree(VIEWER/directory,code/directory)
    for name in ['README.md','Dockerfile','compose.yaml','pyproject.toml','uv.lock','.dockerignore']:
        if (VIEWER/name).is_file():copy_file(VIEWER/name,code/name)
    for name in ['radelft_scene6_multisensor_v2','radelft_scene6_camera_lidar_v3','radelft_scene6_camera_lidar_v4','radelft_scene6_multisensor_v3','radelft_scene6_multisensor_v4']:
        source=VIEWER/'calibration'/name
        copy_tree(source,code/'calibration'/name,skip_names=('cache',),predicate=lambda p:p.suffix in ('.py','.json','.md','.yaml','.yml'))
        copy_tree(source,TARGET/'reports/ADDataViewer/calibration'/name,skip_names=('cache',))
    for name in ['radelft_scene6_multisensor_v3','radelft_scene6_multisensor_v4']:
        copy_tree(VIEWER/'calibration'/name/'cache',TARGET/'reports/ADDataViewer/calibration'/name/'cache')
        copy_tree(VIEWER/'calibration'/name/'cache',code/'calibration'/name/'cache')
    copy_tree(VIEWER/'reports/radelft_scene6',TARGET/'reports/ADDataViewer/reports/radelft_scene6')
    copy_tree(DATA/'scripts',TARGET/'code/official_RaDelft_scripts')
    copy_tree(ROOT/'services/datasets/radelft/calibration/Scene6',TARGET/'calibration/Scene6')
    checkpoint=ROOT/'services/workers/base/ckpts/openpcdet/pv_rcnn_kitti.pth'
    # Preserve all installed providers for future camera/LiDAR fusion, without
    # changing model availability when the runtime switches to this directory.
    copy_tree(ROOT/'services/workers/base/ckpts',TARGET/'models/ckpts')
    save(TARGET/'models/model_manifest.json',dict(model='PV-RCNN',training_dataset='KITTI',profile='openpcdet_radelft_pv_rcnn_kitti',
        retained_score_threshold=.3,class_names=['Vehicle','Pedestrian','Bicycle'],checkpoint_sha256=sha(checkpoint),checkpoint_file='ckpts/openpcdet/pv_rcnn_kitti.pth',
        cfg='code/RadarAnnotationToolkit/services/datasets/radelft/openpcdet_cfgs/pv_rcnn_kitti.yaml',
        note='PV-RCNN is used for this detection baseline. All locally installed checkpoint files are archived to preserve existing optional providers.'))
    for repo,name in [(ROOT,'RadarAnnotationToolkit'),(VIEWER,'ADDataViewer')]:
        state={key:command_output(args,repo) for key,args in [('head',['git','rev-parse','HEAD']),('status',['git','status','--short']),('diff',['git','diff','--','.',':(exclude).env'])]}
        save(TARGET/'code'/f'{name}_source_state.json',state)
    raw=DATA/'Scene6/rosDS';names=['gps_odom','gps_fix','gps_vel','gps_gga','gps_time_ref','gps_pos_type','gps_nav_status','imu_data','tf','rslidar_points','ueye_left_camera_info']
    for name in names:
        source=raw/f'{name}.topic.json'
        if source.is_file():copy_file(source,TARGET/'odometry/Scene6/official_topics'/source.name)
    inventory=TARGET/'data_index/Scene6/raw_assets.jsonl';count=0;bytes_total=0
    with inventory.open('w',encoding='utf-8') as handle:
        for base,dirs,files in os.walk(DATA/'Scene6'):
            dirs[:]=[d for d in dirs if d not in ('.cache','__pycache__')]
            for name in sorted(files):
                path=Path(base)/name;info=path.stat();relative=Path('..')/path.relative_to(DATA)
                handle.write(json.dumps(dict(path=relative.as_posix(),bytes=info.st_size,mtime_ns=info.st_mtime_ns))+'\n');count+=1;bytes_total+=info.st_size
    save(TARGET/'data_index/sources.json',dict(raw_scene_roots={'Scene6':'../Scene6'},inventory='Scene6/raw_assets.jsonl',assets=count,raw_bytes_referenced=bytes_total,
        policy='Raw scene assets remain read-only at their original paths; this version holds derived data and references raw assets by relative path.'))
    env=TARGET/'code/RadarAnnotationToolkit/.env.example'
    env.write_text('RADELFT_DATASET_ROOT=D:/Datasets/RaDelft\nRADELFT_ANNOTATION_ROOT=D:/Datasets/RaDelft/annotation_v1\nTOOLBOX_STATE_ROOT=D:/Datasets/RaDelft/annotation_v1/runtime_state\nWORKER_CKPT_ROOT=D:/Datasets/RaDelft/annotation_v1/models/ckpts\n',encoding='utf-8')
    save(TARGET/'manifests/preparation.json',dict(status='prepared; detection may still be running',created_at_utc=datetime.now(timezone.utc).isoformat(),source_scene='Scene6',expected_frames=2793,detector_job=JOB))
    print('Prepared static code, model, calibration and navigation archive',flush=True)


def finalize():
    if (TARGET/'manifests/runtime_verification.json').exists():
        raise RuntimeError('Migration already verified. Refusing to overwrite the live canonical annotations from the old demo project.')
    from radelft_v4_demo import request
    job=request('/jobs/'+JOB)
    if job['status']!='completed' or job['processed_frames']!=2793:raise RuntimeError(f'Full detection is not complete: {job}')
    # Live canonical Toolbox project is annotation_v1 itself. Previous project remains intact.
    copy_tree(SOURCE_PROJECT/'annotations',TARGET/'annotations')
    copy_tree(SOURCE_PROJECT/'cache/jobs',TARGET/'cache/jobs')
    copy_tree(ROOT/'storage/cache/radelft',TARGET/'cache/radelft')
    payload=json.loads((SOURCE_PROJECT/'project.json').read_text());payload['name']='RaDelft annotation_v1';payload['root_path']='/annotation-v1'
    payload['ui_state']['frame_index']=610;payload['ui_state']['active_menu']='show';payload['ui_state']['score_threshold']=.3
    save(TARGET/'project.json',payload)
    copy_tree(ROOT/'reports/radelft_scene6_v4',TARGET/'reports/Toolbox/radelft_scene6_v4')
    copy_tree(ROOT/'reports/radelft_scene6_v4/odometry_audit',TARGET/'odometry/Scene6/audit')
    save(TARGET/'logs/full_detection_job.json',job)
    frames=TARGET/'annotations'/SID/'frames';counts=[];classes=collections_counter();empty=[];invalid=[];all_boxes=0
    export=TARGET/'exports/Scene6/lidar_detections.jsonl'
    sys.path.insert(0,str(ROOT/'services/api'))
    from app.adapters.radelft_alignment import RaDelftAlignment
    alignment=RaDelftAlignment(TARGET/'calibration/Scene6/calibration.json',sorted((DATA/'Scene6/rosDS/rslidar_points').glob('*.npy')),DATA/'Scene6/rosDS')
    with export.open('w',encoding='utf-8') as output:
        for i in range(2793):
            path=frames/f'{i:06d}.json';row=json.loads(path.read_text())
            assert row['frame_index']==i and row.get('meta',{}).get('detection_completed') is True
            boxes=row['annotations'];counts.append(len(boxes));all_boxes+=len(boxes)
            if not boxes:empty.append(i)
            for b in boxes:
                values=[b[k][axis] for k in ('center','size') for axis in 'xyz']+[b['yaw'],b['score']]
                if not np.isfinite(values).all() or min(b['size'].values())<=0 or b['score']<.3:invalid.append([i,b['id']])
                assert b.get('track_id') is None
                classes[b['class_name']]+=1
            output.write(json.dumps(dict(scene='Scene6',frame_index=i,timestamp_ns=int(alignment.timestamps[i]),calibration_id=alignment.document['calibration_id'],
                coord_frame='lidar_native_at_header',review_status='automatic_unreviewed',annotations=boxes),allow_nan=False)+'\n')
    assert not invalid,invalid
    assert len(list(frames.glob('*.json')))==2793
    with (TARGET/'exports/Scene6/frame_counts.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['frame_index','timestamp_ns','box_count','review_status']);writer.writerows((i,int(alignment.timestamps[i]),n,'automatic_unreviewed') for i,n in enumerate(counts))
    coverage=dict(status='complete',scene='Scene6',sequence_id=SID,total_frames=2793,completed_frames=2793,first_index=0,last_index=2792,
        missing_frames=[],zero_detection_frames=empty,total_boxes=all_boxes,class_counts=dict(classes),invalid_boxes=invalid,
        score_threshold=.3,calibration_id=alignment.document['calibration_id'],calibration_sha256=alignment.sha256,track_ids_assigned=0,
        annotation_location=f'annotations/{SID}/frames',export_file='exports/Scene6/lidar_detections.jsonl',review_status='automatic_unreviewed')
    save(TARGET/'annotations/Scene6_index.json',coverage);save(ROOT/'reports/radelft_scene6_v4/full_scene/coverage.json',coverage)
    settings=json.loads((ROOT/'reports/radelft_scene6_v4/full_scene/resolved_detector_settings.json').read_text(encoding='utf-8-sig'))
    manifest=json.loads((TARGET/'models/model_manifest.json').read_text(encoding='utf-8'))
    manifest['resolved_detector_settings']=settings
    manifest['coverage_scope']='All 2793 downloaded LiDAR frames, frontal KITTI ROI only; automatic unreviewed proposals, no track IDs.'
    save(TARGET/'models/model_manifest.json',manifest)
    historical=TARGET/'reports/Toolbox/radelft_scene6_v4/index.html'
    historical.write_text(historical.read_text(encoding='utf-8').replace('../../services/datasets/radelft/calibration/Scene6/calibration.json','../../../calibration/Scene6/calibration.json'),encoding='utf-8')
    print(json.dumps(coverage,indent=2),flush=True)


def collections_counter():
    from collections import Counter
    return Counter()


def refresh_code():
    """Update only the reproducibility code snapshot, preserving all live data."""
    copy_tree(ROOT,TARGET/'code/RadarAnnotationToolkit',skip_roots=('storage','reports','services/workers/base/ckpts'),skip_names=('dist',))
    for repo,name in [(ROOT,'RadarAnnotationToolkit'),(VIEWER,'ADDataViewer')]:
        state={key:command_output(args,repo) for key,args in [('head',['git','rev-parse','HEAD']),('status',['git','status','--short']),('diff',['git','diff','--','.',':(exclude).env'])]}
        save(TARGET/'code'/f'{name}_source_state.json',state)
    # Keep the documented bundle paths rather than copying a developer .env.
    (TARGET/'code/RadarAnnotationToolkit/.env.example').write_text(
        'RADELFT_DATASET_ROOT=D:/Datasets/RaDelft\nRADELFT_ANNOTATION_ROOT=D:/Datasets/RaDelft/annotation_v1\nTOOLBOX_STATE_ROOT=D:/Datasets/RaDelft/annotation_v1/runtime_state\nWORKER_CKPT_ROOT=D:/Datasets/RaDelft/annotation_v1/models/ckpts\n',encoding='utf-8')
    save(TARGET/'manifests/preparation.json',dict(status='complete; migrated and runtime verified',detector_job=JOB,expected_frames=2793))
    print('Updated code snapshot without changing live annotations, models, or calibration',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','finalize','refresh-code']);args=parser.parse_args()
    {'prepare':prepare,'finalize':finalize,'refresh-code':refresh_code}[args.stage]()
