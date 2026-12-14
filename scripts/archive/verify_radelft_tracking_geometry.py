"""Compare the live API, immutable raw layer, and full-RPY browser projection."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from radelft_v4_demo import request,corners
TARGET=Path('D:/Datasets/RaDelft/annotation_v1');SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a';OUT=ROOT/'reports/radelft_scene6_v4/tracking_v1'


def main():
    base=TARGET/'annotations'/SID;pointer=json.loads((base/'active_layer.json').read_text());fixtures=[];rows=[]
    for i in [0,408,580,600,610,619,1200,1900,2463,2792]:
        live=request(f'/sequences/{SID}/frames/{i}');raw=request(f'/sequences/{SID}/frames/{i}?annotation_layer=detections')
        disk=json.loads((base/'tracking_runs'/pointer['run_id']/'frames'/f'{i:06d}.json').read_text())['annotations']
        assert live['annotations']==disk
        original=json.loads((base/'frames'/f'{i:06d}.json').read_text())['annotations']
        for a,b in zip(raw['annotations'],original):
            for key in ['id','score','center','size','yaw']:assert a[key]==b[key]
        assert len(raw['annotations'])==len(original)
        cal=live['calibration'];assert cal['calibration_sha256']=='ebb3a5f1d20fd79d229f179ad59cf0cbe0ba38b223c74023d86deb954cf303dd'
        T=np.array(cal['camera_rgb_lidar_to_camera']);P=np.array(cal['camera_rgb_projection_matrix'])
        for box in disk:
            points=corners(box);camera=points@T[:3,:3].T+T[:3,3];projection=np.column_stack([camera,np.ones(8)])@P.T
            pixels=[(p[:2]/p[2]).tolist() if q[2]>1e-5 else None for p,q in zip(projection,camera)]
            fixtures.append(dict(box=box,corners=points.tolist(),calibration=cal,pixels=pixels))
        rows.append(dict(frame_index=i,current_boxes=len(disk),raw_boxes=len(original),api_equals_disk=True))
    (OUT/'projection_fixture.json').write_text(json.dumps(fixtures,allow_nan=False))
    (OUT/'live_api_verification.json').write_text(json.dumps(dict(active_run=pointer['run_id'],sampled_frames=rows,calibration_unchanged=True),indent=2))
    print(json.dumps(dict(sampled_frames=len(rows),boxes_for_projection=len(fixtures))))


if __name__=='__main__':main()
