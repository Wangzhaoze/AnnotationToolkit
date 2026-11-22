"""Seal/backup single-frame v2, then offline-track the four requested classes.

Commercial subtypes share LiDAR association; bicycle observations may bridge a
motorcycle track. No car-only/bicycle-only track is published. Image evidence
changes semantics only. Full SE3 LiDAR map poses and point-supported fills are
handled by the existing CamLabel3D-derived tracker.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,copy,hashlib,json,sys,time,zipfile
from collections import Counter,defaultdict
from datetime import datetime,timezone
import numpy as np
from radelft_annotation_v2_raw import ROOT,DATA,RUN,SID,save
sys.path.insert(0,str(ROOT/'services/workers/base'))
from tracking.offline import OfflineLidarTracker,xyz,rotation,oriented_iou

RUN_ID='nuscenes32_commercial_motor_v2'
BASE=DATA/'annotations'/SID
TRACK=BASE/'tracking_runs'/RUN_ID
OUT=DATA/'tracking/Scene6/commercial_motor_v2'
TARGETS=('bus','truck','van','motorcycle')

def prune_synthetic_duplicates(output,summaries):
    """Measured objects win over competing fills; keep their rejected provenance."""
    by_id={s['track_id']:s for s in summaries};rejected=[]
    for index,rows in output.items():
        ordered=sorted(rows,key=lambda b:(b['source_stage']!='detected',-by_id[b['track_id']]['supported_observations'],-b['score']))
        kept=[]
        for b in ordered:
            duplicate=next((a for a in kept if a['class_name']!='motorcycle' and b['class_name']!='motorcycle'
                and (a['source_stage']!='detected' or b['source_stage']!='detected')
                and np.linalg.norm(xyz(a['center'])-xyz(b['center']))<(np.linalg.norm(xyz(a['size']))+np.linalg.norm(xyz(b['size'])))/2
                and oriented_iou(xyz(a['center']),rotation(a),xyz(a['size']),xyz(b['center']),rotation(b),xyz(b['size']))>.3),None)
            if duplicate:rejected.append(dict(frame_index=index,track_id=b['track_id'],reason='competing_synthetic_vehicle',retained_track=duplicate['track_id']))
            else:kept.append(b)
        output[index]=kept
    counts=Counter(b['track_id'] for rows in output.values() for b in rows)
    return [dict(s,output_boxes=counts[s['track_id']]) for s in summaries if counts[s['track_id']]],rejected

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def seal():
    sealed=RUN/'SEALED.json'
    if sealed.exists():
        record=json.loads(sealed.read_text());backup=DATA/record['backup']
        assert backup.is_file() and sha(backup)==record['backup_sha256'];return record
    required=[RUN/name/f'{i:06d}{suffix}' for name,suffix in [('frames','.json'),('raw/centerpoint','.json.gz'),('raw/voxelnext','.json.gz'),('van_2d','.json'),('calibration','.json')] for i in range(2793)]
    assert all(p.is_file() for p in required),'All model, semantic and fused frames must be complete before backup'
    required += [RUN/name for name in ['raw_manifest.json','fusion_manifest.json','timeline.json']]
    files=[dict(path=p.relative_to(RUN).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in required]
    counts=Counter();van_frames=[]
    for i in range(2793):
        rows=json.loads((RUN/'frames'/f'{i:06d}.json').read_text())['annotations'];counts.update(b['class_name'] for b in rows)
        assert all(b['score']>.5 and b.get('track_id') is None for b in rows)
        if any(b['class_name']=='van' for b in rows):van_frames.append(i)
    save(RUN/'singleframe_sha256.json',dict(files=files))
    backup=DATA/'backups/Scene6_nuscenes32_all_v2_singleframe.zip';backup.parent.mkdir(parents=True,exist_ok=True)
    temporary=backup.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in required+[RUN/'singleframe_sha256.json']:z.write(p,p.relative_to(RUN).as_posix())
    with zipfile.ZipFile(temporary) as z:
        assert z.testzip() is None
        for row in files:assert hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256']
    os.replace(temporary,backup)
    result=dict(status='complete',frames=2793,class_counts=counts,van_frames=van_frames,backup=backup.relative_to(DATA).as_posix(),
        backup_sha256=sha(backup),file_manifest_sha256=sha(RUN/'singleframe_sha256.json'),sealed_at=datetime.now(timezone.utc).isoformat(),
        note='Backup verified before tracking. Single-frame detections are never overwritten by tracking.')
    save(sealed,result);print('SEALED '+json.dumps(result,ensure_ascii=False),flush=True);return result

def choose_class(observations,fixed_size,group):
    votes=Counter();van_frames=[]
    for index,b in observations:
        votes[b['class_name']]+=b['score']**2
        if b['class_name']=='van' and b.get('detection',{}).get('van_evidence'):van_frames.append(index)
    total=sum(votes.values());counts=Counter(b['class_name'] for _,b in observations)
    if group=='motor':
        kind='motorcycle' if counts['motorcycle']>=3 and votes['motorcycle']/max(total,1e-6)>=.2 else None
    elif len(set(van_frames))>=2 and votes['van']/max(total,1e-6)>=.15 and fixed_size['x']<=9:
        kind='van'
    else:
        kind=max(('bus','truck'),key=lambda k:votes[k])
        if counts[kind]<3 or votes[kind]/max(total,1e-6)<.2:kind=None
    return kind,dict(weighted_votes=dict(votes),observation_counts=dict(counts),van_evidence_frames=sorted(set(van_frames)),
                     class_source='temporal_semantic_vote',class_review_required=True)

def track(sealed):
    if (TRACK/'run.json').exists() and json.loads((TRACK/'run.json').read_text())['status']=='complete':
        print('Tracking already complete; verify/publish without recomputing',flush=True);return
    TRACK.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    old=json.loads((BASE/'active_layer.json').read_text())
    if old['run_id']==RUN_ID:raise ValueError('Incomplete run is unexpectedly active')
    save(TRACK/'run.json',dict(run_id=RUN_ID,status='staging',parent_layer=old['run_id'],input_detection_run=RUN.relative_to(DATA).as_posix(),
        immutable_backup_sha256=sealed['backup_sha256'],target_classes=TARGETS,method='lidar_only',camera_use='van semantic subclass only'))
    # Snapshot all original annotation bytes and calibration; never rewrite them.
    snapshot=[dict(path=p.relative_to(DATA).as_posix(),sha256=sha(p)) for p in sorted((BASE/'frames').glob('*.json'))]
    snapshot += [dict(path='calibration/Scene6/calibration.json',sha256=sha(DATA/'calibration/Scene6/calibration.json'))]
    save(TRACK/'protected_inputs_sha256.json',dict(files=snapshot))
    pose=np.load(DATA/'odometry/Scene6/lidar_tracking_v1/poses.npz');timeline=json.loads((RUN/'timeline.json').read_text())['frames']
    cache={p.name:p for p in (DATA/'cache/radelft/Scene6/points').glob('*/*.npy')}
    raw=[json.loads((RUN/'frames'/f'{i:06d}.json').read_text())['annotations'] for i in range(2793)]
    source={(i,b['id']):b for i,rows in enumerate(raw) for b in rows};output=defaultdict(list);reports={};summaries=[];rejected=[]
    for group,kinds,category,prefix in [('commercial',('car','truck','bus','van'),'Vehicle','V2C-'),('motor',('bicycle','motorcycle'),'Bicycle','V2M-')]:
        frames=[]
        for i in range(2793):
            boxes=[]
            for b in raw[i]:
                if b['class_name'] not in kinds:continue
                item=copy.deepcopy(b);item['class_name']=category;boxes.append(item)
            frames.append(dict(frame_index=i,timestamp=(int(pose['timestamps_ns'][i])-int(pose['timestamps_ns'][0]))/1e9,
                annotations=boxes,ego_pose=pose['T_map_from_lidar'][i].tolist(),world_frame='Scene6_lidar_map_v1',
                pose_review_required=bool(pose['review_required'][i]),point_cloud_path=str(cache[Path(timeline[i]['lidar_path']).name])))
        cfg=dict(input_score_threshold=.5,track_id_prefix=prefix,class_size_bounds={'Vehicle':([1.4,.65,.55],[25,3.6,4.8]),'Bicycle':([.45,.18,.55],[4.5,2.5,3.0])},
                 class_speed_limits={'Vehicle':35,'Bicycle':35},max_range_m=65,backfill_frames=50,forward_frames=20,max_fill_gap_frames=30)
        last=[-1]
        def progress(done,total,index):
            percent=int(done/total*100)//10*10
            if percent>last[0]:print(json.dumps(dict(group=group,percent=percent,frame=index)),flush=True);last[0]=percent
        result,report=OfflineLidarTracker().run(frames,cfg,progress=progress);reports[group]=report
        observations=defaultdict(list)
        for frame in result:
            for b in frame['annotations']:
                if b['source_stage']=='detected':observations[b['track_id']].append((frame['frame_index'],source[frame['frame_index'],b['id']]))
        accepted={}
        for summary in report['tracks']:
            uid=summary['track_id'];kind,evidence=choose_class(observations[uid],summary['fixed_size'],group)
            if kind in ('bus','truck') and summary['supported_observations']<5:
                rejected.append(dict(track_id=uid,reason='commercial_class_requires_five_real_observations',**evidence));continue
            if not kind:rejected.append(dict(track_id=uid,reason='no_confirmed_requested_class',**evidence));continue
            accepted[uid]=(kind,evidence);summaries.append(dict(summary,class_name=kind,semantic_evidence=evidence))
        for frame in result:
            i=frame['frame_index']
            for b in frame['annotations']:
                if b['track_id'] not in accepted:continue
                kind,evidence=accepted[b['track_id']];b['class_name']=kind;b['source_model']='LiDAR-only Offline v2 / nuScenes32'
                original=source.get((i,b['id']));b['detection']=copy.deepcopy(original['detection']) if original else None
                b['tracking'].update(semantic_class_source='track_vote',semantic_review_required=True,geometry_association='lidar_only',
                    camera_geometry=False,original_detection_class=original['class_name'] if original else None)
                output[i].append(b)
    summaries,synthetic_rejections=prune_synthetic_duplicates(output,summaries)
    for i in range(2793):save(TRACK/'frames'/f'{i:06d}.json',dict(sequence_id=SID,frame_index=i,annotations=output[i],annotations_2d=[],
        meta=dict(detection_completed=True,tracking_run_id=RUN_ID,input_detection_run='nuscenes32_all_v2',tracking_method='lidar_only',review_status='automatic_unreviewed')))
    totals=Counter(b['class_name'] for rows in output.values() for b in rows)
    report=dict(method='lidar_only',frames=2793,target_classes=TARGETS,counts=dict(totals),tracks=summaries,
        track_counts=dict(Counter(s['class_name'] for s in summaries)),group_reports=reports,semantic_rejections=rejected,synthetic_rejections=synthetic_rejections,
        camera_geometry=False,camera_use='automatic SAM3 van subtype evidence; no image association or geometry fitting',
        world_frame='Scene6_lidar_map_v1',review_status='automatic_unreviewed',backup=sealed)
    save(TRACK/'report.json',report);save(OUT/'tracking_report.json',report)
    for row in snapshot:assert sha(DATA/row['path'])==row['sha256'],'Protected input changed'
    manifest=json.loads((RUN/'singleframe_sha256.json').read_text())
    for row in manifest['files']:assert sha(RUN/row['path'])==row['sha256'],'Single-frame input changed during tracking'
    run=json.loads((TRACK/'run.json').read_text());run['status']='complete';save(TRACK/'run.json',run)
    print(json.dumps(dict(status='tracking_complete',class_counts=totals,track_counts=report['track_counts'])),flush=True)

def publish():
    assert json.loads((TRACK/'run.json').read_text())['status']=='complete'
    old=json.loads((BASE/'active_layer.json').read_text())
    if old['run_id']!=RUN_ID:save(BASE/'previous_active_layer.json',old)
    save(BASE/'detection_source.json',dict(path=(RUN/'frames').relative_to(DATA).as_posix(),run='nuscenes32_all_v2',immutable=True))
    save(BASE/'active_layer.json',dict(run_id=RUN_ID,method='lidar_only',report=f'tracking_runs/{RUN_ID}/report.json'))
    print('Published completed v2 layer',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--publish',action='store_true');args=p.parse_args()
    while not (RUN/'fusion_progress.json').is_file() or json.loads((RUN/'fusion_progress.json').read_text()).get('status')!='complete':
        if not args.watch:raise ValueError('Fusion is not complete')
        time.sleep(5)
    sealed=seal();track(sealed)
    if args.publish:publish()

if __name__=='__main__':main()
