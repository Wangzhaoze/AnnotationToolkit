"""Real-sequence commercial subtype/association validation before publishing."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import copy,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from radelft_annotation_v2_raw import RUN,DATA,ROOT,save
from radelft_annotation_v2_track import choose_class
from tracking.offline import OfflineLidarTracker
from review_radelft_annotation_v2 import camera_overlay

def main():
    pose=np.load(DATA/'odometry/Scene6/lidar_tracking_v1/poses.npz');timeline=json.loads((RUN/'timeline.json').read_text())['frames']
    cache={p.name:p for p in (DATA/'cache/radelft/Scene6/points').glob('*/*.npy')};frames=[];sources={}
    for i in range(540,781):
        rows=json.loads((RUN/'frames'/f'{i:06d}.json').read_text())['annotations'];sources.update({(i,b['id']):b for b in rows});boxes=[]
        for b in rows:
            if b['class_name'] not in ('car','truck','bus','van'):continue
            item=copy.deepcopy(b);item['class_name']='Vehicle';boxes.append(item)
        frames.append(dict(frame_index=i,timestamp=(int(pose['timestamps_ns'][i])-int(pose['timestamps_ns'][540]))/1e9,
            annotations=boxes,ego_pose=pose['T_map_from_lidar'][i].tolist(),world_frame='Scene6_lidar_map_v1',
            point_cloud_path=str(cache[Path(timeline[i]['lidar_path']).name])))
    result,report=OfflineLidarTracker().run(frames,dict(track_id_prefix='PROBE-',class_size_bounds={'Vehicle':([1.4,.65,.55],[25,3.6,4.8])},max_range_m=65))
    observations=defaultdict(list)
    for frame in result:
        for b in frame['annotations']:
            if b['source_stage']=='detected':observations[b['track_id']].append((frame['frame_index'],sources[frame['frame_index'],b['id']]))
    kinds={s['track_id']:choose_class(observations[s['track_id']],s['fixed_size'],'commercial') for s in report['tracks']}
    out=ROOT/'reports/radelft_scene6_v4/annotation_v2';out.mkdir(exist_ok=True)
    selected=[]
    for frame in result:
        frame['annotations']=[dict(b,class_name=kinds[b['track_id']][0]) for b in frame['annotations'] if kinds[b['track_id']][0]]
        if frame['frame_index']==662:
            selected=frame['annotations'];print(json.dumps(selected),flush=True)
        if frame['frame_index'] in (620,640,660,662,670,680,700,740,780):
            i=frame['frame_index'];cal=json.loads((RUN/'calibration'/f'{i:06d}.json').read_text());path=Path(timeline[i]['camera']['rgb']['path'].replace('/workspace-data/radelft','D:/Datasets/RaDelft'))
            camera_overlay(Image.open(path).convert('RGB'),frame['annotations'],cal,True).save(out/f'probe_{i:06d}.jpg',quality=94)
    save(out/'probe_tracks_0540_0780.json',dict(results=result,tracks=[dict(s,semantic=kinds[s['track_id']]) for s in report['tracks'] if kinds[s['track_id']][0]]))
    van=[b for b in selected if b['class_name']=='van' and 15<b['center']['x']<25 and -6<b['center']['y']<0]
    assert van,'Right-side white van must survive real-sequence tracking'
    print('Right-side van track confirmed: '+van[0]['track_id'],flush=True)

if __name__=='__main__':main()
