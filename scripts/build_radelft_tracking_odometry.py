"""Header-referenced full-SE3 LiDAR map poses for offline box tracking.

Re-register v4 deskewed scans every 0.5s, then distribute each endpoint correction
over the preserved scan-motion prior. The scene map is a fixed local gauge, not
a surveyed ENU pose of the GNSS antenna. No flat-road constraint is applied.
"""
from pathlib import Path
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,json,concurrent.futures,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'services/api'))
from app.adapters.radelft_alignment import RaDelftAlignment,fractional_motion
from audit_radelft_odometry import icp

DATA=Path('D:/Datasets/RaDelft');TARGET=DATA/'annotation_v1'
OUT=ROOT/'reports/radelft_scene6_v4/tracking_v1/odometry'


def register(item):
    i,j,p,q,seed=item
    try:
        B,metrics=icp(np.load(p)[:,:3],np.load(q)[:,:3],np.asarray(seed))
        accepted=metrics['fitness']>.60 and metrics['plane_rms_m']<.20
        delta=B@np.linalg.inv(seed)
        accepted=accepted and np.linalg.norm(delta[:3,3])<.8 and np.linalg.norm(__import__('scipy').spatial.transform.Rotation.from_matrix(delta[:3,:3]).as_rotvec())<np.deg2rad(5)
        return dict(i=i,j=j,B=B.tolist() if accepted else seed,accepted=bool(accepted),**metrics)
    except Exception as exc:return dict(i=i,j=j,B=seed,accepted=False,error=str(exc))


def main():
    OUT.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    ros=DATA/'Scene6/rosDS';files=sorted((ros/'rslidar_points').glob('*.npy'))
    align=RaDelftAlignment(TARGET/'calibration/Scene6/calibration.json',files,ros)
    corrected={p.name:p for p in (TARGET/'cache/radelft/Scene6/points').rglob('*.npy')}
    assert len(corrected)==len(files)==2793
    stops=list(range(0,len(files),5))
    if stops[-1]!=len(files)-1:stops.append(len(files)-1)
    log=OUT/'keyframe_registration.json';done=json.loads(log.read_text()) if log.exists() else [];known={(r['i'],r['j']) for r in done};work=[]
    for i,j in zip(stops[:-1],stops[1:]):
        seed=np.eye(4)
        for k in range(i,j):seed=align.motions[k]@seed
        if (i,j) not in known:work.append((i,j,str(corrected[files[i].name]),str(corrected[files[j].name]),seed.tolist()))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(register,work):
            done.append(row);log.write_text(json.dumps(done,indent=2))
            if len(done)%25==0:print(f'Registered {len(done)}/{len(stops)-1} header-time keyframe pairs',flush=True)
    rows={(r['i'],r['j']):r for r in done};poses=np.repeat(np.eye(4)[None],len(files),axis=0);review=np.zeros(len(files),dtype=bool)
    for i,j in zip(stops[:-1],stops[1:]):
        row=rows[i,j];desired=np.linalg.inv(np.asarray(row['B']));relative=np.eye(4);relative_poses=[relative.copy()]
        for k in range(i,j):relative=relative@np.linalg.inv(align.motions[k]);relative_poses.append(relative.copy())
        correction=desired@np.linalg.inv(relative_poses[-1])
        for k in range(i+1,j+1):
            fraction=(int(align.timestamps[k])-int(align.timestamps[i]))/(int(align.timestamps[j])-int(align.timestamps[i]))
            poses[k]=poses[i]@fractional_motion(correction,fraction)@relative_poses[k-i]
        if not row['accepted']:review[i:j+1]=True
    assert np.isfinite(poses).all()
    np.savez_compressed(OUT/'poses.npz',timestamps_ns=align.timestamps,T_map_from_lidar=poses,review_required=review,calibration_sha256=np.array(align.sha256),
                        world_frame=np.array('Scene6_lidar_map_v1'),pose_reference=np.array('native LiDAR header'),source=np.array('0.5s fresh deskewed point-plane ICP with v4 inter-keyframe motion'))
    report=dict(frames=len(files),registered_keyframe_pairs=len(done),accepted_pairs=sum(r['accepted'] for r in done),fallback_pairs=sum(not r['accepted'] for r in done),
                review_frames=int(review.sum()),world_frame='Scene6_lidar_map_v1',not_absolute_geodetic=True,flat_height_constraint=False,
                calibration_sha256=align.sha256,elapsed_s=time.perf_counter()-started)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
