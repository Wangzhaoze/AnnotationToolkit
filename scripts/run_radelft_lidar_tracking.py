"""Reproducible dry-run of the new worker tracker without changing annotations."""
from pathlib import Path
import json,sys,time,os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'services/workers/base'))
from tracking.offline import OfflineLidarTracker
TARGET=Path('D:/Datasets/RaDelft/annotation_v1');SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a';OUT=ROOT/'reports/radelft_scene6_v4/tracking_v1'


def main():
    pose=np.load(OUT/'odometry/poses.npz');files=sorted(Path('D:/Datasets/RaDelft/Scene6/rosDS/rslidar_points').glob('*.npy'));cache={p.name:p for p in (TARGET/'cache/radelft/Scene6/points').rglob('*.npy')};frames=[]
    for i,path in enumerate(files):
        raw=json.loads((TARGET/'annotations'/SID/'frames'/f'{i:06d}.json').read_text())
        frames.append(dict(frame_index=i,timestamp=int(pose['timestamps_ns'][i])/1e9,annotations=raw['annotations'],ego_pose=pose['T_map_from_lidar'][i].tolist(),
                           point_cloud_path=str(cache[path.name]),world_frame=str(pose['world_frame']),pose_review_required=bool(pose['review_required'][i])))
    start=time.perf_counter();last=[0]
    def progress(done,total,index):
        if done-last[0]>=100:print(f'Tracking {done}/{total} frame {index}',flush=True);last[0]=done
    results,report=OfflineLidarTracker().run(frames,progress=progress)
    with (OUT/'dry_run_frames.jsonl').open('w') as stream:
        for row in results:stream.write(json.dumps(row,allow_nan=False)+'\n')
    report['elapsed_s']=time.perf_counter()-start;(OUT/'dry_run_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(seconds=report['elapsed_s'],tracks=len(report['tracks']),counts=report['counts'],motion_counts=report['motion_counts'])),flush=True)


if __name__=='__main__':main()
