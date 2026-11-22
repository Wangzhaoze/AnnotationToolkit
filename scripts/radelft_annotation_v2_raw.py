"""Resumeable full-scene two-model inference. Never changes existing labels."""
from pathlib import Path
import argparse,gzip,hashlib,json,os,time,urllib.request

ROOT=Path(__file__).resolve().parents[1];DATA=Path('D:/Datasets/RaDelft/annotation_v1')
RUN=DATA/'detection_runs/Scene6/nuscenes32_all_v2';SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a'
PROFILES={'centerpoint':'openpcdet_radelft_centerpoint_nuscenes_radelft32','voxelnext':'openpcdet_radelft_voxelnext_nuscenes_radelft32'}


def request(url,payload=None):
    req=urllib.request.Request(url,data=json.dumps(payload).encode() if payload else None,headers={'Content-Type':'application/json'})
    for attempt in range(5 if payload is None else 1):
        try:
            with urllib.request.urlopen(req,timeout=300) as response:return json.load(response)
        except (OSError,ValueError):
            if payload is not None or attempt==4:raise
            time.sleep(2)


def save(path,value,compressed=False):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp')
    text=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if compressed:text=gzip.compress(text,compresslevel=3)
    temp.write_bytes(text);os.replace(temp,path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=2792);p.add_argument('--chunk',type=int,default=8);args=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    timeline_file=RUN/'timeline.json'
    timeline=json.loads(timeline_file.read_text()) if timeline_file.is_file() else request(f'http://127.0.0.1:8000/sequences/{SID}/timeline')
    if not timeline_file.exists():save(timeline_file,timeline)
    frames=timeline['frames'];assert len(frames)==2793
    config={m:(ROOT/f'services/datasets/radelft/openpcdet_cfgs/{m}_nuscenes_radelft32.yaml').read_text() for m in PROFILES}
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    manifest=RUN/'raw_manifest.json'
    if manifest.is_file():assert json.loads(manifest.read_text())['config_sha256']==signature,'Existing raw run uses different configuration'
    else:save(manifest,dict(scene='Scene6',sequence_id=SID,frames=2793,models=PROFILES,config_sha256=signature,model_configs=config,
        calibration_sha256=hashlib.sha256((DATA/'calibration/Scene6/calibration.json').read_bytes()).hexdigest(),
        note='Original native-class outputs, prior to seven-class merging, van subtype tagging or tracking.'))
    cache={path.name:path for path in (DATA/'cache/radelft/Scene6/points').glob('*/*.npy')};assert len(cache)==2793
    started=time.monotonic();processed=0
    for first in range(args.start,args.end+1,args.chunk):
        indices=list(range(first,min(first+args.chunk,args.end+1)))
        for model,profile in PROFILES.items():
            missing=[i for i in indices if not (RUN/'raw'/model/f'{i:06d}.json.gz').is_file()]
            if not missing:continue
            items=[]
            for i in missing:
                raw=Path(frames[i]['lidar_path']);cached=cache[raw.name]
                items.append(dict(frame_index=i,pointcloud_path='/annotation-v1/'+cached.relative_to(DATA).as_posix(),organized_pointcloud_path=frames[i]['lidar_path']))
            payload=dict(model_profile_id=profile,items=items)
            for attempt in range(3):
                try:
                    response=request('http://127.0.0.1:8010/infer/openpcdet',payload);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2)
            result={r['frame_index']:r for r in response['results']};assert set(result)==set(missing)
            for i in missing:save(RUN/'raw'/model/f'{i:06d}.json.gz',dict(result[i],model=model,profile_id=profile,config_sha256=signature),True)
        processed+=len(indices)
        if first%32==0 or first+args.chunk>args.end:
            counts={m:len(list((RUN/'raw'/m).glob('*.json.gz'))) for m in PROFILES};elapsed=time.monotonic()-started
            save(RUN/'raw_progress.json',dict(status='running',last_frame=indices[-1],raw_model_frames=counts,elapsed_seconds=elapsed))
            print(json.dumps(dict(frame=indices[-1],of=args.end,raw_model_frames=counts,elapsed_seconds=round(elapsed,1),new_frames_per_second=round(processed/max(elapsed,.001),2))),flush=True)
    counts={m:len(list((RUN/'raw'/m).glob('*.json.gz'))) for m in PROFILES}
    save(RUN/'raw_progress.json',dict(status='complete' if all(n==2793 for n in counts.values()) else 'partial',raw_model_frames=counts,elapsed_seconds=time.monotonic()-started))
    print(json.dumps(dict(status='finished_requested_range',counts=counts)),flush=True)


if __name__=='__main__':main()
