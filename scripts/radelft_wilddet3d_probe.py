"""Run a non-destructive, reproducible camera-only WildDet3D frame experiment."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SID = '74a46371-f4dd-53d5-b3dd-ab8f6949477a'
WORKER = r'''
import os,sys,json,time
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
sys.path.insert(0,'/workspace/services/workers/base/WildDet3D')
import numpy as np, torch
from PIL import Image
from wilddet3d import build_model,preprocess
from vis4d.data.const import AxisMode
from vis4d.op.box.box3d import boxes3d_to_corners
torch.set_num_threads(6)
t=time.monotonic()
model=build_model(checkpoint='/workspace/services/workers/base/ckpts/wilddet3d/wilddet3d_alldata_all_prompt_v1.0.pt',
    score_threshold=cfg['threshold'],score_3d_threshold=0.1,skip_pretrained=True,use_predicted_intrinsics=False)
image=np.asarray(Image.open(cfg['image_path']).convert('RGB'),dtype=np.float32)
data=preprocess(image,np.asarray(cfg['K'],dtype=np.float32))
kwargs=dict(images=data['images'].cuda(),intrinsics=data['intrinsics'].cuda()[None],
    input_hw=[data['input_hw']],original_hw=[data['original_hw']],padding=[data['padding']])
if cfg.get('box'):
    kwargs.update(input_boxes=[cfg['box']],prompt_text='geometric: van')
else:
    kwargs.update(input_texts=cfg['prompts'])
warm=time.monotonic()
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    outputs=model(**kwargs)
torch.cuda.synchronize()
boxes2d,boxes3d,scores,scores2d,scores3d,classes,depth=outputs[:7]
def arr(v):return v.detach().float().cpu().numpy().tolist()
rows=[]
for group in range(len(boxes3d)):
    corners=boxes3d_to_corners(boxes3d[group].float(),AxisMode.OPENCV)
    for i in range(len(boxes3d[group])):
        cid=int(classes[group][i]);rows.append(dict(class_id=cid,prompt=(cfg['prompts'][cid] if not cfg.get('box') else 'geometric: van'),
            box2d=arr(boxes2d[group][i]),box3d_camera_wlh_qwxyz=arr(boxes3d[group][i]),corners_camera=arr(corners[i]),
            score=float(scores[group][i]),score_2d=float(scores2d[group][i]),score_3d=float(scores3d[group][i])))
result=dict(frame_index=cfg['frame_index'],input=cfg,boxes=rows,camera_only=True,lidar_used_for_inference=False,
    dtype='float32 weights / bfloat16 autocast',load_seconds=warm-t,inference_seconds=time.monotonic()-warm,
    peak_allocated_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
print('PROBE_RESULT_JSON='+json.dumps(result,allow_nan=False),flush=True)
'''


def main():
    p=argparse.ArgumentParser();p.add_argument('--frame',type=int,default=663)
    p.add_argument('--prompts',nargs='+',default=['van','truck'])
    p.add_argument('--threshold',type=float,default=.3)
    p.add_argument('--box',nargs=4,type=float)
    args=p.parse_args()
    out=ROOT/f'reports/radelft_scene6_v4/wilddet3d_{args.frame:04d}';out.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f'http://127.0.0.1:8000/sequences/{SID}/frames/{args.frame}',timeout=60) as r:
        detail=json.load(r)
    tag='geometric_van' if args.box else '_'.join(args.prompts)
    K=detail['calibration']['camera_rgb_intrinsics'];K=K.get('K',K) if isinstance(K,dict) else K
    cfg=dict(frame_index=args.frame,image_path=detail['camera']['rgb']['path'],K=K,
             prompts=args.prompts,threshold=args.threshold,box=args.box)
    (out/f'{tag}_request.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    source='cfg='+repr(cfg)+'\n'+WORKER
    process=subprocess.Popen(['docker','compose','exec','-T','worker-base','python','-u','-'],
        cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    process.stdin.write(source);process.stdin.close()
    result=None
    with (out/f'{tag}_inference.log').open('w',encoding='utf-8') as log:
        for line in process.stdout:
            log.write(line);log.flush()
            if line.startswith('PROBE_RESULT_JSON='):
                result=json.loads(line.split('=',1)[1])
            else:print(line.rstrip(),flush=True)
    if process.wait()!=0 or result is None:raise RuntimeError(f'Inference failed; see {out}/{tag}_inference.log')
    result['calibration']=detail['calibration'];result['sequence_id']=SID
    (out/f'{tag}_raw.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(output=str(out/f'{tag}_raw.json'),detections=len(result['boxes']),
        load_seconds=result['load_seconds'],inference_seconds=result['inference_seconds'],boxes=result['boxes'])),flush=True)


if __name__=='__main__':main()
