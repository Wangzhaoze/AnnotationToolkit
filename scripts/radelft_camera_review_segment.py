"""All synchronized frames, seven real SAM3 instance masks, resumable and read-only to labels."""
from pathlib import Path
import argparse,gzip,hashlib,json,os,time
from radelft_annotation_v2_raw import request,save
ROOT=Path(__file__).resolve().parents[1]

def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def paths(config):
    data=Path(config['annotation_root']);run=data/'camera_review_runs'/config['sequence_id']/config['run_id'];return data,run

def prepare(cfg):
    data,run=paths(cfg);run.mkdir(parents=True,exist_ok=True);signature=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    if (run/'config.json').exists():assert load(run/'config.json')['signature']==signature,'Changed review settings require a new run_id'
    else:save(run/'config.json',dict(config=cfg,signature=signature))
    timeline=load(data/cfg['timeline'])['frames']
    if not (run/'baseline/COMPLETE.json').exists():
        source=data/'annotations'/cfg['sequence_id']/'tracking_runs'/cfg['input_tracking_run']/'frames';manifest=[]
        for i in range(len(timeline)):
            p=source/f'{i:06d}.json';payload=load(p);save(run/'baseline/frames'/p.name,payload);manifest.append(dict(frame_index=i,source_sha256=digest(p),snapshot_sha256=digest(run/'baseline/frames'/p.name)))
        save(run/'baseline/COMPLETE.json',dict(frames=len(timeline),source_tracking_run=cfg['input_tracking_run'],files=manifest,
            calibration_sha256=digest(data/'calibration/Scene6/calibration.json'),pose_sha256=digest(data/cfg['poses'])))
    return data,run,timeline

def cached(data,cfg,i):
    candidates=[data/cfg['input_pipeline']/'camera_tests'/cfg['model_id']/f'{i:06d}.json',
        data/cfg['input_pipeline']/'camera_tests'/cfg['model_id']/f'{i:06d}_extra.json',
        data/'camera_runs'/cfg['sequence_id']/cfg['model_id']/'frames'/f'{i:06d}.json']
    for path in candidates:
        if not path.exists():continue
        row=load(path)
        if [x['prompt'] for x in row.get('prompts_completed',[])]!=cfg['prompts']:continue
        if row.get('inference_config',{}).get('score_threshold',.5)!=cfg['segmentation_score_threshold']:continue
        if not all(a.get('inference',{}).get('mask_encoding')=='packed_bits_zlib_base64' for a in row['annotations']):continue
        return row,str(path)
    return None,None

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/pipelines/radelft_scene6_camera_review_v1.json');args=p.parse_args();cfg=load(args.config)
    data,run,timeline=prepare(cfg);started=time.monotonic();done=0;reused=0
    order=list(dict.fromkeys([662,663,348,516,564,408,610,1000,1600,2200,2670,*range(len(timeline))]))
    for i in order:
        target=run/'segmentation'/f'{i:06d}.json.gz'
        if target.exists():continue
        match=timeline[i]['camera'].get('rgb')
        if not match or not match.get('available'):
            save(target,dict(frame_index=i,annotations=[],unavailable=True),True);continue
        row,source=cached(data,cfg,i)
        if row is None:
            payload=dict(model_id=cfg['model_id'],score_threshold=cfg['segmentation_score_threshold'],text_prompts=cfg['prompts'],items=[dict(frame_index=i,image_path=match['path'])])
            for attempt in range(4):
                try:row=request('http://127.0.0.1:8010/infer/yolo',payload)['results'][0];break
                except Exception:
                    if attempt==3:raise
                    time.sleep(2)
        else:reused+=1
        assert [x['prompt'] for x in row['prompts_completed']]==cfg['prompts']
        row.update(source_image=match['path'],camera_match=match,review_run=cfg['run_id'],inference_threshold=cfg['segmentation_score_threshold'],reused_from=source)
        save(target,row,True);done+=1
        if done%16==0 or done<4:
            count=len(list((run/'segmentation').glob('*.json.gz')));elapsed=time.monotonic()-started
            status=dict(status='running',frames_done=count,frames_total=len(timeline),last_frame=i,reused=reused,elapsed_seconds=round(elapsed,1),new_frames_per_second=round(done/max(elapsed,.001),3))
            save(run/'segmentation_progress.json',status);print(json.dumps(status),flush=True)
    count=len(list((run/'segmentation').glob('*.json.gz')));assert count==len(timeline)
    save(run/'segmentation_progress.json',dict(status='complete',frames_done=count,frames_total=len(timeline),prompts=cfg['prompts'],elapsed_seconds=time.monotonic()-started))
    print('All synchronized seven-class instance segmentations complete',flush=True)

if __name__=='__main__':main()
