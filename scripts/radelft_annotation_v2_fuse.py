"""Seven-class, single-frame proposals. Camera supplies van subtype, never geometry.

The six nuScenes native classes are retained; van is an explicitly unreviewed
camera-supported subclass. Every choice and suppressed model alternative is saved.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,copy,gzip,hashlib,json,sys,time
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from radelft_annotation_v2_raw import ROOT,DATA,RUN,SID,PROFILES,request,save
sys.path.insert(0,str(ROOT/'services/workers/base'))
from tracking.offline import xyz,rotation,vec,oriented_iou

CLASSES=('car','truck','bus','van','pedestrian','bicycle','motorcycle')
SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])/2
RULE=dict(version=2,score_strictly_above=.5,nms_3d_iou=.25,van_camera_score=.65,van_image_iou=.5,
          van_dimensions_min=[3.8,1.5,1.85],van_dimensions_max=[8.5,2.9,3.5],camera_geometry=False)

def family(name):return 'vehicle' if name in ('car','truck','bus','van') else 'cycle' if name in ('bicycle','motorcycle') else name

def point_support(box,points,tree):
    center=xyz(box['center']);half=xyz(box['size'])/2
    ids=tree.query_ball_point(center,float(np.linalg.norm(half)+.3))
    local=(points[ids,:3]-center)@rotation(box)
    inside=np.all(abs(local)<=half+.15,axis=1)&(local[:,2]>-half[2]+.15)
    surface=np.min(abs(abs(local[inside])-half),axis=1) if inside.any() else np.array([])
    return dict(points=int(inside.sum()),near_surface_points=int((surface<.2).sum()))

def iou2d(a,b):
    a=np.array(a);b=np.array(b);inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return float(inter/max(1e-6,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))

def projected_bbox(box,cal):
    T=np.array(cal['camera_rgb_lidar_to_camera']);K=np.array(cal['camera_rgb_intrinsics']['K'])
    p=(SIGNS*xyz(box['size']))@rotation(box).T+xyz(box['center']);p=p@T[:3,:3].T+T[:3,3]
    if p[:,2].min()<=.1:return None
    q=p@K.T;uv=q[:,:2]/q[:,2,None]
    if not np.isfinite(uv).all():return None
    bbox=np.r_[uv.min(axis=0),uv.max(axis=0)];bbox[[0,2]]=np.clip(bbox[[0,2]],0,1936);bbox[[1,3]]=np.clip(bbox[[1,3]],0,1216)
    return bbox if np.all(bbox[2:]>bbox[:2]) else None

def fuse(raw,points,cue,cal,T):
    tree=cKDTree(points[:,:3]);candidates=[]
    for model,rows in raw.items():
        for source in rows:
            kind=source['class_name'].lower()
            if kind not in CLASSES or float(source['score'])<=RULE['score_strictly_above']:continue
            dims=xyz(source['size'])
            if not np.isfinite(np.r_[dims,xyz(source['center']),source['yaw']]).all() or np.any(dims<.15) or max(dims)>25:continue
            box=copy.deepcopy(source);support=point_support(box,points,tree)
            minimum=(12,8) if family(kind)=='vehicle' else (3,2) if kind=='pedestrian' else (4,3)
            if support['points']<minimum[0] or support['near_surface_points']<minimum[1]:continue
            priority=(0 if model=='centerpoint' and kind in ('car','truck') else 1 if model=='voxelnext' and kind=='bus' else 2 if kind=='bus' else 3) if family(kind)=='vehicle' else 0
            box['id']=model+'-'+box['id'];box['class_name']=kind
            box['detection']=dict(geometry_source=model,raw_class=kind,point_support=support,geometry_edited=False,
                                  alternatives=[],semantic_conflict=False,review_status='automatic_unreviewed')
            candidates.append((priority,-box['score'],box))
    chosen=[]
    for _,__,box in sorted(candidates,key=lambda a:a[:2]):
        duplicate=next((b for b in chosen if family(b['class_name'])==family(box['class_name']) and
            np.linalg.norm(xyz(b['center'])-xyz(box['center']))<(np.linalg.norm(xyz(b['size']))+np.linalg.norm(xyz(box['size'])))/2 and
            oriented_iou(xyz(b['center']),rotation(b),xyz(b['size']),xyz(box['center']),rotation(box),xyz(box['size']))>RULE['nms_3d_iou']),None)
        if duplicate:
            alternative={k:copy.deepcopy(v) for k,v in box.items() if k!='detection'}
            duplicate['detection']['alternatives'].append(alternative)
            duplicate['detection']['semantic_conflict']|=box['class_name']!=duplicate['class_name'];continue
        chosen.append(box)
    # Assign one automatic image cue to at most one LiDAR box.
    matches=[]
    for bi,b in enumerate(chosen):
        if family(b['class_name'])!='vehicle':continue
        dims=xyz(b['size'])
        if np.any(dims<RULE['van_dimensions_min']) or np.any(dims>RULE['van_dimensions_max']):continue
        if b['class_name']=='bus' and not any(a['class_name'] in ('car','truck') for a in b['detection']['alternatives']):continue
        bbox=projected_bbox(b,cal)
        if bbox is None:continue
        for ci,(image_box,score) in enumerate(zip(cue['boxes'],cue['scores'])):
            overlap=iou2d(bbox,image_box)
            if score>=RULE['van_camera_score'] and overlap>=RULE['van_image_iou']:matches.append((overlap*score,bi,ci,overlap,bbox.tolist()))
    used_boxes=set();used_cues=set()
    for _,bi,ci,overlap,bbox in sorted(matches,reverse=True):
        if bi in used_boxes or ci in used_cues:continue
        used_boxes.add(bi);used_cues.add(ci);b=chosen[bi];b['class_name']='van'
        b['detection']['van_evidence']=dict(model='SAM3',prompt='van',score=cue['scores'][ci],image_box=cue['boxes'][ci],
             projected_lidar_box=bbox,image_iou=overlap,automatic_full_image=True,manual_prompt=False,subtype_review_required=True)
    for b in chosen:
        b.update(track_id=None,source_stage='detected',world_frame='Scene6_lidar_map_v1',world_center=vec(T[:3,:3]@xyz(b['center'])+T[:3,3]),
                 world_rotation_xyzw=Rotation.from_matrix(T[:3,:3]@rotation(b)).as_quat().tolist())
    return chosen

def main():
    p=argparse.ArgumentParser();p.add_argument('--frames',type=int,nargs='+');p.add_argument('--watch',action='store_true');args=p.parse_args()
    timeline=json.loads((RUN/'timeline.json').read_text())['frames'];poses=np.load(DATA/'odometry/Scene6/lidar_tracking_v1/poses.npz')
    cache={p.name:p for p in (DATA/'cache/radelft/Scene6/points').glob('*/*.npy')}
    signature=hashlib.sha256((Path(__file__).read_text()+json.dumps(RULE,sort_keys=True)).encode()).hexdigest()
    if not args.frames:
        path=RUN/'fusion_manifest.json'
        if path.exists():assert json.loads(path.read_text())['pipeline_sha256']==signature,'Fusion code changed; use a new run'
        else:save(path,dict(rule=RULE,pipeline_sha256=signature,classes=CLASSES,raw_manifest='raw_manifest.json',van_resolution=1008))
    indices=args.frames or range(len(timeline));counts=Counter()
    for i in indices:
        out=RUN/'frames'/f'{i:06d}.json'
        if out.exists():
            old=json.loads(out.read_text());assert old['meta']['pipeline_sha256']==signature,'Existing fused frame uses different code'
            counts.update(b['class_name'] for b in old['annotations']);continue
        paths=[RUN/'raw'/m/f'{i:06d}.json.gz' for m in PROFILES]+[RUN/'van_2d'/f'{i:06d}.json']
        while not all(path.is_file() for path in paths):
            if not args.watch:raise FileNotFoundError(f'Frame {i} dependencies incomplete')
            time.sleep(3)
        raw={m:json.loads(gzip.decompress(path.read_bytes()))['annotations'] for m,path in zip(PROFILES,paths)}
        cue=json.loads(paths[-1].read_text());calpath=RUN/'calibration'/f'{i:06d}.json'
        if calpath.exists():cal=json.loads(calpath.read_text())
        else:
            cal=request(f'http://127.0.0.1:8000/sequences/{SID}/frames/{i}/calibration');save(calpath,cal)
        points=np.load(cache[Path(timeline[i]['lidar_path']).name]);boxes=fuse(raw,points,cue,cal,poses['T_map_from_lidar'][i])
        save(out,dict(sequence_id=SID,frame_index=i,annotations=boxes,annotations_2d=[],meta=dict(detection_completed=True,
            pipeline_sha256=signature,detection_run='nuscenes32_all_v2',tracking_applied=False,review_status='automatic_unreviewed',
            camera_geometry=False,camera_van_subtype=True,world_frame='Scene6_lidar_map_v1',timestamp_ns=int(poses['timestamps_ns'][i]))))
        counts.update(b['class_name'] for b in boxes)
        if i%32==0 or args.frames:
            save(RUN/'fusion_progress.json',dict(last_frame=i,counts=counts));print(json.dumps(dict(frame=i,counts=counts)),flush=True)
    if not args.frames:save(RUN/'fusion_progress.json',dict(status='complete',frames=len(timeline),counts=counts))

if __name__=='__main__':main()
