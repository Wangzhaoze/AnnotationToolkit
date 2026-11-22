"""Auditable detector comparison; never writes annotation layers or raw data."""
from pathlib import Path
import argparse,json,subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/radelft_scene6_v4/openpcdet_vehicle_benchmark'
SETTINGS={
 'beam32_phase1':{'beams':32,'beam_phase':1},'beam32_phase2':{'beams':32,'beam_phase':2},'beam32_phase3':{'beams':32,'beam_phase':3},
 'beam32_deterministic':{'beams':32,'shuffle':False},
 'sweep3_32k':{'sweeps':3,'sample_points':32000},
 'beam32':{'beams':32},'beam64':{'beams':64},
 'beam32_sweep3':{'beams':32,'sweeps':3},'beam32_sweep5':{'beams':32,'sweeps':5},
 'scale010':{'intensity_scale':.1},'scale025':{'intensity_scale':.25},'scale050':{'intensity_scale':.5},
 'beam32_scale025':{'beams':32,'intensity_scale':.25},
 'legacy':{},'raw_full':{},'unit_full':{'intensity':'unit'},'zero_full':{'intensity':'zero'},
 'raw_32k':{'sample_points':32000},'raw_80k':{'sample_points':80000},
 'sweep5_32k':{'sweeps':5,'sample_points':32000},'unit_sweep5_32k':{'sweeps':5,'sample_points':32000,'intensity':'unit'},
 'sweep10_24k':{'sweeps':10,'sample_points':24000},
 'raw_yaw90':{'yaw_degrees':90},'raw_yaw180':{'yaw_degrees':180},'raw_yaw270':{'yaw_degrees':270},
 'raw_tile24':{'tile_x':24},'sweep5_tile24':{'sweeps':5,'sample_points':32000,'tile_x':24},
 'raw_zup03':{'z_shift':-.3},'raw_zdown03':{'z_shift':.3},
}
MODELS={
 'centerpoint_nuscenes_forward':('centerpoint_nuscenes_forward.yaml','centerpoint_nuscenes.pth'),
 'voxelnext_nuscenes_forward':('voxelnext_nuscenes_forward.yaml','voxelnext_nuscenes.pth'),
 'voxelnext_nuscenes':('voxelnext_nuscenes.yaml','voxelnext_nuscenes.pth'),
 'pv_rcnn_kitti':('pv_rcnn_kitti.yaml','pv_rcnn_kitti.pth'),
 'pointpillar_kitti':('pointpillar_kitti.yaml','pointpillar_kitti.pth'),
 'second_kitti':('second_kitti.yaml','second_kitti.pth'),
 'pointpillar_nuscenes':('pointpillar_nuscenes.yaml','pointpillar_multihead_nuscenes.pth'),
 'centerpoint_nuscenes':('centerpoint_nuscenes.yaml','centerpoint_nuscenes.pth'),
}


def main():
 p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',default=list(MODELS));p.add_argument('--frames',nargs='+',type=int,default=[662,663])
 p.add_argument('--variants',nargs='+',default=['legacy','raw_full','unit_full','raw_32k','sweep5_32k']);p.add_argument('--tag',default='initial')
 args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);worker=(ROOT/'scripts/benchmark_radelft_worker.py').read_text(encoding='utf-8')
 for model in args.models:
  cfg,ckpt=MODELS[model];job=dict(model=model,frames=args.frames,variants=args.variants,settings=SETTINGS,
       config_file='/workspace/services/datasets/radelft/openpcdet_cfgs/'+cfg,checkpoint='/workspace/services/workers/base/ckpts/openpcdet/'+ckpt)
  if model=='voxelnext_nuscenes' or model.endswith('_forward'):
   job['yaml_text']=(ROOT/'services/datasets/radelft/openpcdet_cfgs'/cfg).read_text()
  prefix=OUT/f'{args.tag}_{model}';prefix.with_suffix('.request.json').write_text(json.dumps(job,indent=2),encoding='utf-8')
  process=subprocess.Popen(['docker','compose','exec','-T','worker-base','python','-u','-'],cwd=ROOT,
       stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
  process.stdin.write('JOB='+repr(job)+'\n'+worker);process.stdin.close()
  with prefix.with_suffix('.log').open('w',encoding='utf-8') as log,prefix.with_suffix('.jsonl').open('w',encoding='utf-8') as records:
   for line in process.stdout:
    log.write(line);log.flush()
    if line.startswith('BENCHMARK_JSON='):
     row=json.loads(line.split('=',1)[1]);records.write(json.dumps(row,allow_nan=False)+'\n');records.flush()
     if row['event']=='prediction':
      valid=[a for a in row['annotations'] if a['class_name'].lower() in ('car','truck','bus','vehicle') and 2<a['size']['x']<18 and .8<a['size']['y']<4 and 1<a['size']['z']<5]
      near=[a for a in valid if 14<a['center']['x']<25 and -5<a['center']['y']<0 and a['score']>.05]
      far=[a for a in valid if 40<a['center']['x']<58 and abs(a['center']['y'])<4 and a['score']>.05]
      print(json.dumps(dict(model=model,variant=row['variant'],frame=row['frame_index'],points=row['input_points'],seconds=round(row['seconds'],2),
        van_candidates=[(b['class_name'],round(b['score'],3),[round(b['center'][a],2) for a in 'xyz'],[round(b['size'][a],2) for a in 'xyz']) for b in near],
        bus_candidates=[(b['class_name'],round(b['score'],3),[round(b['center'][a],2) for a in 'xyz'],[round(b['size'][a],2) for a in 'xyz']) for b in far])),flush=True)
     else:print(json.dumps(row),flush=True)
    elif 'Not updated weight' not in line and ('ERROR' in line or 'Traceback' in line):print(line.rstrip(),flush=True)
  print(json.dumps(dict(model=model,exit_code=process.wait(),results=str(prefix.with_suffix('.jsonl')))),flush=True)


if __name__=='__main__':main()
