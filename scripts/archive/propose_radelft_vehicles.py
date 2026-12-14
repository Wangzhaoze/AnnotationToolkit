"""Read-only two-model LiDAR vehicle proposals, with explicit class conflicts."""
from pathlib import Path
import argparse,copy,hashlib,json,sys,time,urllib.request
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'services/workers/base'))
from tracking.offline import oriented_iou,xyz,rotation
OUT=ROOT/'reports/radelft_scene6_v4/openpcdet_vehicle_benchmark'
DATA=Path('D:/Datasets/RaDelft/annotation_v1');SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a'
PROFILES={'centerpoint':'openpcdet_radelft_centerpoint_nuscenes_radelft32','voxelnext':'openpcdet_radelft_voxelnext_nuscenes_radelft32'}


def fetch(path,payload=None,base='http://127.0.0.1:8000'):
    request=urllib.request.Request(base+path,data=json.dumps(payload).encode() if payload else None,
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=180) as response:return json.load(response)


def overlap(a,b):return oriented_iou(xyz(a['center']),rotation(a),xyz(a['size']),xyz(b['center']),rotation(b),xyz(b['size']))


def support(box,points):
    p=(points[:,:3]-xyz(box['center']))@rotation(box);half=xyz(box['size'])/2
    m=np.all(abs(p)<=half+.15,axis=1)&(p[:,2]>-half[2]+.2)
    surface=np.min(abs(abs(p[m])-half),axis=1) if m.any() else np.array([])
    return dict(points=int(m.sum()),near_surface_points=int((surface<.2).sum()))


def propose(raw_by_model,points,threshold=.5):
    candidates=[]
    for model,boxes in raw_by_model.items():
      for raw in boxes:
        kind=raw['class_name'].lower()
        if kind not in ('car','truck','bus') or raw['score']<threshold:continue
        dims=xyz(raw['size'])
        if not np.isfinite(np.r_[xyz(raw['center']),dims,raw['yaw']]).all() or np.any(dims<.3) or max(dims)>25:continue
        box=copy.deepcopy(raw);evidence=support(box,points)
        if evidence['points']<12 or evidence['near_surface_points']<8:continue
        priority=0 if model=='centerpoint' and kind in ('car','truck') else 1 if model=='voxelnext' and kind=='bus' else 2 if kind=='bus' else 3
        box['id']=f'{model}-{box["id"]}';candidates.append((priority,-box['score'],model,box,evidence))
    candidates.sort(key=lambda r:r[:2]);selected=[];metadata={}
    for priority,_,model,box,evidence in candidates:
        duplicate=next((s for s in selected if overlap(box,s)>.25),None)
        if duplicate:
            meta=metadata[duplicate['id']];meta['alternatives'].append(dict(model=model,class_name=box['class_name'],score=box['score'],annotation=box))
            if box['class_name']!=duplicate['class_name']:meta['semantic_conflict']=True
            continue
        selected.append(box);metadata[box['id']]=dict(geometry_source=model,point_support=evidence,semantic_conflict=False,alternatives=[],
            review_status='automatic_unreviewed',geometry_edited=False)
    return selected,metadata


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--frames',type=int,nargs='+',default=[662,663]);parser.add_argument('--score',type=float,default=.5)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);rawdir=OUT/'deployed';rawdir.mkdir(exist_ok=True)
    pose=np.load(DATA/'odometry/Scene6/lidar_tracking_v1/poses.npz');files=sorted(Path('D:/Datasets/RaDelft/Scene6/rosDS/rslidar_points').glob('*.npy'))
    signature=hashlib.sha256((Path(__file__).read_text()+json.dumps(args.score)+''.join((ROOT/f'services/datasets/radelft/openpcdet_cfgs/{m}_nuscenes_radelft32.yaml').read_text() for m in PROFILES)).encode()).hexdigest()
    records=[]
    for frame in args.frames:
        out=rawdir/f'{frame:06d}_proposals.json'
        if out.is_file() and json.loads(out.read_text())['pipeline_signature']==signature:
            records.append(json.loads(out.read_text()));continue
        detail=fetch(f'/sequences/{SID}/frames/{frame}');source=files[frame];cache=next((DATA/'cache/radelft/Scene6/points').glob('*/'+source.name));points=np.load(cache)
        raw={};timings={}
        for model,profile in PROFILES.items():
            t=time.monotonic();request=dict(model_profile_id=profile,items=[dict(frame_index=frame,
                pointcloud_path='/annotation-v1/'+cache.relative_to(DATA).as_posix(),
                organized_pointcloud_path='/workspace-data/radelft/Scene6/rosDS/rslidar_points/'+source.name)])
            result=fetch('/infer/openpcdet',request,base='http://127.0.0.1:8010');timings[model]=time.monotonic()-t
            (rawdir/f'{frame:06d}_{model}.json').write_text(json.dumps(dict(request=request,response=result),indent=2),encoding='utf-8')
            raw[model]=result['results'][0]['annotations']
        boxes,meta=propose(raw,points,args.score);T=pose['T_map_from_lidar'][frame]
        for b in boxes:
            b['world_center']=dict(zip('xyz',map(float,T[:3,:3]@xyz(b['center'])+T[:3,3])))
            b['world_rotation_xyzw']=Rotation.from_matrix(T[:3,:3]@rotation(b)).as_quat().tolist();b['world_frame']='Scene6_lidar_map_v1'
        record=dict(frame_index=frame,toolbox_display_frame=frame+1,timestamp_ns=int(pose['timestamps_ns'][frame]),pipeline_signature=signature,
            score_threshold=args.score,annotations=boxes,proposal_metadata=meta,timing_seconds=timings,calibration=detail['calibration'],
            review_status='automatic_unreviewed',camera_used_for_inference=False,raw_model_counts={m:len(v) for m,v in raw.items()})
        out.write_text(json.dumps(record,indent=2),encoding='utf-8');records.append(record)
        print(json.dumps(dict(frame=frame,proposals=len(boxes),seconds=timings,vehicles=[(b['id'],b['class_name'],round(b['score'],3),[round(b['center'][a],2) for a in 'xyz']) for b in boxes])),flush=True)
    (OUT/'vehicle_proposals.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records),encoding='utf-8')


if __name__=='__main__':main()
