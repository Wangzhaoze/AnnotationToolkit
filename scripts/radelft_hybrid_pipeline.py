"""Versioned dual-branch LiDAR annotation pipeline with exact provenance.

Verified existing model outputs are an inference cache, never edited. Branches
are independently associated/optimized in full SE3 before explicit merge rules.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,copy,hashlib,json,sys,time,zipfile
from collections import Counter,defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'services/workers/base'))
from tracking.offline import OfflineLidarTracker,xyz,rotation,oriented_iou,vec
from radelft_annotation_v2_raw import save
from radelft_annotation_v2_track import choose_class,prune_synthetic_duplicates

def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ref(i,b):return dict(frame_index=i,prediction_id=b['id'],model=b['source_model'],model_id=b['detection']['model_id'],score=b['score'],class_name=b['class_name'],source=b['detection']['source_file'])

class Pipeline:
    def __init__(self,path):
        self.cfg=load(path);self.data=Path(self.cfg['annotation_root']);self.sid=self.cfg['sequence_id'];self.name=self.cfg['run_id']
        self.base=self.data/'annotations'/self.sid;self.run=self.data/'pipeline_runs'/self.cfg['scene']/self.name
        self.nu=self.data/self.cfg['nuscenes_input_run'];self.pose=np.load(self.data/self.cfg['odometry']);self.timeline=load(self.nu/'timeline.json')['frames'];self.n=len(self.timeline)
        self.signature=hashlib.sha256((json.dumps(self.cfg,sort_keys=True)+sha(Path(__file__))+sha(ROOT/'services/workers/base/tracking/offline.py')+sha(ROOT/'services/workers/base/tracking/yaw.py')).encode()).hexdigest()
        self.cache={p.name:p for p in (self.data/f'cache/radelft/{self.cfg["scene"]}/points').glob('*/*.npy')};assert len(self.cache)==self.n
        self.run.mkdir(parents=True,exist_ok=True)
        if (self.run/'config.json').exists():assert load(self.run/'config.json')['pipeline_sha256']==self.signature,'Changed pipeline needs a new run_id'
        else:save(self.run/'config.json',dict(config=self.cfg,pipeline_sha256=self.signature))

    def prepare(self):
        if (self.run/'inputs/COMPLETE.json').exists():return
        calibrated=sha(self.data/self.cfg['calibration']);assert load(self.nu/'raw_manifest.json')['calibration_sha256']==calibrated
        old={r['path']:r for r in load(self.data/'manifests/initial_sha256.json')['files']};snapshot=[];counts={};all_files=[]
        assert sha(self.data/'calibration/Scene6/calibration.json')==old['calibration/Scene6/calibration.json']['sha256']
        for branch in ('pvrcnn_kitti','nuscenes32'):
            count=Counter()
            for i in range(self.n):
                source=self.base/'frames'/f'{i:06d}.json' if branch=='pvrcnn_kitti' else self.nu/'frames'/f'{i:06d}.json'
                digest=sha(source)
                if branch=='pvrcnn_kitti':assert digest==old[source.relative_to(self.data).as_posix()]['sha256'],'PV-RCNN cache was changed'
                snapshot.append(dict(path=source.relative_to(self.data).as_posix(),sha256=digest));rows=[];T=self.pose['T_map_from_lidar'][i]
                for raw in load(source)['annotations']:
                    b=copy.deepcopy(raw);kind=b['class_name'].lower();kind={'vehicle':'car','person':'pedestrian'}.get(kind,kind)
                    if branch=='pvrcnn_kitti' and kind not in self.cfg['routes'][branch]:continue
                    b['class_name']=kind;b['track_id']=None;b['source_stage']='detected';b['id']=('P3-' if branch=='pvrcnn_kitti' else 'N3-')+b['id']
                    d=b.get('detection') or {};model=d.get('geometry_source','pvrcnn_kitti');model_id='openpcdet_radelft_pv_rcnn_kitti' if branch=='pvrcnn_kitti' else f'openpcdet_radelft_{model}_nuscenes_radelft32'
                    d.update(branch=branch,model_id=model_id,source_file=source.relative_to(self.data).as_posix(),original_prediction_id=raw['id'],
                        original_class=raw['class_name'],original_score=raw['score'],original_geometry={k:raw.get(k,0) for k in ('center','size','yaw','roll','pitch')},
                        reused_verified_inference=True,manual_reviewed=False)
                    b['detection']=d;b['world_center']=vec(T[:3,:3]@xyz(b['center'])+T[:3,3]);b['world_rotation_xyzw']=Rotation.from_matrix(T[:3,:3]@rotation(b)).as_quat().tolist();b['world_frame']='Scene6_lidar_map_v1'
                    rows.append(b);count[kind]+=1
                target=self.run/branch/'detections'/f'{i:06d}.json';save(target,dict(frame_index=i,annotations=rows));all_files.append(target)
            counts[branch]=dict(count)
        save(self.run/'inputs/source_sha256.json',dict(files=snapshot,calibration_sha256=calibrated,pose_sha256=sha(self.data/self.cfg['odometry']),
            nuScenes_sealed_manifest=load(self.nu/'SEALED.json'),note='Same installed weights, v4 deskew and model outputs; no repeat inference or altered source boxes.'))
        archive=self.data/'backups'/f'{self.cfg["scene"]}_{self.name}_singleframe.zip';archive.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for p in all_files+[self.run/'config.json',self.run/'inputs/source_sha256.json']:z.write(p,p.relative_to(self.run).as_posix())
        with zipfile.ZipFile(archive.with_suffix('.tmp')) as z:
            assert z.testzip() is None
            for p in all_files:assert hashlib.sha256(z.read(p.relative_to(self.run).as_posix())).hexdigest()==sha(p)
        os.replace(archive.with_suffix('.tmp'),archive)
        save(self.run/'inputs/COMPLETE.json',dict(frames=self.n,counts=counts,backup=archive.relative_to(self.data).as_posix(),sha256=sha(archive)))
        print(json.dumps(dict(stage='singleframe_backed_up',counts=counts)),flush=True)

    def frames(self,raw,kinds,category):
        out=[]
        for i,rows in enumerate(raw):
            boxes=[]
            for b in rows:
                if kinds is not None and b['class_name'] not in kinds:continue
                b=copy.deepcopy(b);b['class_name']=category if category else {'car':'Vehicle','pedestrian':'Pedestrian','bicycle':'Bicycle'}[b['class_name']];boxes.append(b)
            out.append(dict(frame_index=i,timestamp=(int(self.pose['timestamps_ns'][i])-int(self.pose['timestamps_ns'][0]))/1e9,annotations=boxes,
                ego_pose=self.pose['T_map_from_lidar'][i].tolist(),world_frame='Scene6_lidar_map_v1',pose_review_required=bool(self.pose['review_required'][i]),
                point_cloud_path=str(self.cache[Path(self.timeline[i]['lidar_path']).name])))
        return out

    def decorate(self,result,summaries,sources,branch):
        observations=defaultdict(list);by_id={s['track_id']:s for s in summaries}
        for f in result:
            for b in f['annotations']:
                if b['source_stage']=='detected':observations[b['track_id']].append((f['frame_index'],sources[f['frame_index'],b['id']]))
        for f in result:
            i=f['frame_index']
            for b in f['annotations']:
                uid=b['track_id'];obs=observations[uid];indices=np.array([r[0] for r in obs]);pos=int(np.searchsorted(indices,i));near=int(np.argmin(abs(indices-i)))
                selected=sorted(set([0,len(obs)-1,near,max(0,pos-1),min(len(obs)-1,pos)]));references=[ref(*obs[k]) for k in selected]
                original=sources.get((i,b['id'])) if b['source_stage']=='detected' else None
                models=sorted(set(o['detection']['model_id'] for _,o in obs));b['source_model']=original['source_model'] if original else 'tracking_fill'
                b['detection']=copy.deepcopy(original['detection']) if original else dict(branch=branch,model_id=None,original_score=None,original_geometry=None)
                b['detection'].update(model_sources=models,reference_observations=references,
                    score_semantics='original_model_score' if original else 'median_track_observation_score')
                b['tracking'].update(branch=branch,model_sources=models,reference_observations=references,
                    geometry_optimized=True,raw_geometry_preserved_in_detection=True,camera_association=False,
                    pipeline_run=self.name,score_is_detection=bool(original),source_detection_score=original['score'] if original else None)
        return observations

    def tracking(self,branch):
        if (self.run/branch/'COMPLETE.json').exists():return
        raw=[load(self.run/branch/'detections'/f'{i:06d}.json')['annotations'] for i in range(self.n)];sources={(i,b['id']):b for i,rows in enumerate(raw) for b in rows}
        groups=[('base',None,None,'P3-')] if branch=='pvrcnn_kitti' else [('commercial',('car','truck','bus','van'),'Vehicle','N3C-'),('motor',('bicycle','motorcycle'),'Bicycle','N3M-')]
        combined=defaultdict(list);summaries=[];reports={};semantic_rejections=[]
        for group,kinds,category,prefix in groups:
            cfg=dict(self.cfg['tracker'],input_score_threshold=self.cfg['input_score_threshold'],track_id_prefix=prefix);last=[-1]
            def progress(done,total,index):
                percent=int(done/total*10)*10
                if percent>last[0]:print(json.dumps(dict(stage='tracking',branch=branch,group=group,percent=percent)),flush=True);last[0]=percent
            results,report=OfflineLidarTracker().run(self.frames(raw,kinds,category),cfg,progress=progress);reports[group]=report
            obs=self.decorate(results,report['tracks'],sources,branch);accepted={}
            for s in report['tracks']:
                uid=s['track_id']
                if branch=='pvrcnn_kitti':kind={'Vehicle':'car','Pedestrian':'pedestrian','Bicycle':'bicycle'}[s['class_name']];evidence=None
                else:
                    kind,evidence=choose_class(obs[uid],s['fixed_size'],group)
                    if kind not in self.cfg['routes'][branch] or kind=='bus' and s['supported_observations']<5:
                        semantic_rejections.append(dict(track_id=uid,reason='outside_route_or_insufficient_class_evidence',evidence=evidence));continue
                accepted[uid]=kind;summaries.append(dict(s,class_name=kind,semantic_evidence=evidence))
            for f in results:
                for b in f['annotations']:
                    if b['track_id'] in accepted:b['class_name']=accepted[b['track_id']];combined[f['frame_index']].append(b)
        summaries,rejections=prune_synthetic_duplicates(combined,summaries) if branch=='nuscenes32' else (summaries,[])
        for i in range(self.n):save(self.run/branch/'tracks'/f'{i:06d}.json',dict(frame_index=i,annotations=combined[i]))
        report=dict(branch=branch,frames=self.n,tracks=summaries,group_reports=reports,semantic_rejections=semantic_rejections,synthetic_rejections=rejections)
        save(self.run/branch/'report.json',report);save(self.run/branch/'COMPLETE.json',dict(tracks=len(summaries),boxes=sum(map(len,combined.values())),status='complete'))

    def merge(self):
        if (self.run/'COMPLETE.json').exists():return
        layer=self.base/'tracking_runs'/self.name;conflicts=[];summaries=[];class_counts=Counter();stages=Counter();uid_counts=Counter();sizes={};worst=0
        for branch in ('pvrcnn_kitti','nuscenes32'):summaries+=load(self.run/branch/'report.json')['tracks']
        for i in range(self.n):
            base=load(self.run/'pvrcnn_kitti/tracks'/f'{i:06d}.json')['annotations'];special=load(self.run/'nuscenes32/tracks'/f'{i:06d}.json')['annotations'];keep=[]
            for b in base:
                winner=None;best=0
                for a in special:
                    if not ((b['class_name']=='car' and a['class_name'] in ('bus','van')) or (b['class_name']=='bicycle' and a['class_name']=='motorcycle')):continue
                    if np.linalg.norm(xyz(a['center'])-xyz(b['center']))>(np.linalg.norm(xyz(a['size']))+np.linalg.norm(xyz(b['size'])))/2:continue
                    iou=oriented_iou(xyz(a['center']),rotation(a),xyz(a['size']),xyz(b['center']),rotation(b),xyz(b['size']));va=np.prod(xyz(a['size']));vb=np.prod(xyz(b['size']));inter=iou*(va+vb)/(1+iou);iom=inter/min(va,vb)
                    if iom>self.cfg['merge']['intersection_over_smaller_volume'] and iom>best:winner=a;best=iom
                if winner:
                    record=dict(frame_index=i,retained_track=winner['track_id'],suppressed_track=b['track_id'],retained_class=winner['class_name'],suppressed_class=b['class_name'],
                        retained_score=winner['score'],suppressed_score=b['score'],intersection_over_smaller_volume=float(best),reason='configured_specialist_priority',review_required=True)
                    conflicts.append(record);winner['tracking'].setdefault('cross_branch_conflicts',[]).append(record)
                else:keep.append(b)
            rows=keep+special;ids=set();T=self.pose['T_map_from_lidar'][i]
            for b in rows:
                uid=b['track_id'];assert uid not in ids;ids.add(uid);dims=xyz(b['size'])
                if uid in sizes:np.testing.assert_allclose(dims,sizes[uid],atol=1e-10)
                else:sizes[uid]=dims
                err=np.max(abs(T[:3,:3]@xyz(b['center'])+T[:3,3]-xyz(b['world_center'])));worst=max(worst,float(err));assert err<1e-6
                assert b['detection']['model_sources'] and b['tracking']['reference_observations']
                assert b['tracking']['point_support']['points']>=2
                if b['source_stage']=='detected':assert b['tracking']['source_detection_score']>self.cfg['input_score_threshold']
                else:assert b['tracking']['source_detection_score'] is None and not b['tracking']['score_is_detection']
                class_counts[b['class_name']]+=1;stages[b['source_stage']]+=1;uid_counts[uid]+=1
            payload=dict(sequence_id=self.sid,frame_index=i,annotations=rows,annotations_2d=[],meta=dict(detection_completed=True,tracking_run_id=self.name,pipeline_sha256=self.signature,camera_association=False))
            save(layer/'frames'/f'{i:06d}.json',payload)
            singles=load(self.run/'pvrcnn_kitti/detections'/f'{i:06d}.json')['annotations']+[b for b in load(self.run/'nuscenes32/detections'/f'{i:06d}.json')['annotations'] if b['class_name'] in self.cfg['routes']['nuscenes32']]
            save(self.run/'singleframe_merged'/f'{i:06d}.json',dict(frame_index=i,annotations=singles))
        tracks=[dict(s,output_boxes=uid_counts[s['track_id']]) for s in summaries if uid_counts[s['track_id']]]
        report=dict(run_id=self.name,frames=self.n,tracks=tracks,track_counts=dict(Counter(s['class_name'] for s in tracks)),class_counts=class_counts,stage_counts=stages,
            cross_branch_conflicts=conflicts,branch_reports={b:f'{b}/report.json' for b in ('pvrcnn_kitti','nuscenes32')},
            validation=dict(unique_ids=True,fixed_size=True,provenance_on_all_boxes=True,max_center_roundtrip_error_m=worst,point_support_checked=True,full_se3=True),
            review_status='automatic_unreviewed',camera_association=False,raw_inputs=load(self.run/'inputs/COMPLETE.json'))
        for row in load(self.run/'inputs/source_sha256.json')['files']:assert sha(self.data/row['path'])==row['sha256']
        save(self.run/'report.json',report);save(layer/'report.json',report);save(layer/'run.json',dict(run_id=self.name,status='complete',method='lidar_only',parent_layer=load(self.base/'active_layer.json')['run_id'],pipeline=self.run.relative_to(self.data).as_posix()))
        save(self.run/'COMPLETE.json',dict(status='complete',frames=self.n,track_counts=report['track_counts'],boxes=sum(class_counts.values()),pipeline_sha256=self.signature))
        print(json.dumps(load(self.run/'COMPLETE.json')),flush=True)

    def publish(self):
        assert load(self.run/'COMPLETE.json')['status']=='complete';old=load(self.base/'active_layer.json')
        if old['run_id']!=self.name:save(self.base/'previous_active_layer.json',old)
        save(self.base/'detection_source.json',dict(path=(self.run/'singleframe_merged').relative_to(self.data).as_posix(),run=self.name,immutable=True))
        save(self.base/'active_layer.json',dict(run_id=self.name,method='lidar_only',report=f'tracking_runs/{self.name}/report.json'))
        print('Published '+self.name,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/pipelines/radelft_scene6_hybrid_v3.json');p.add_argument('--publish',action='store_true');args=p.parse_args()
    pipeline=Pipeline(args.config);pipeline.prepare();pipeline.tracking('pvrcnn_kitti');pipeline.tracking('nuscenes32');pipeline.merge()
    if args.publish:pipeline.publish()

if __name__=='__main__':main()
