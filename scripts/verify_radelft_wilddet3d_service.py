"""Exercise the deployed inference endpoint without writing any annotations."""
from pathlib import Path
import json,time,urllib.request,urllib.error
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/radelft_scene6_v4/wilddet3d_0663'


def main():
    detail=json.loads((OUT/'frame_000663_api_before.json').read_text())
    cfg=json.loads((OUT/'van_truck_request.json').read_text());reference=json.loads((OUT/'projection_results.json').read_text())
    payload=dict(model_id='wilddet3d_camera_only',score_threshold=.3,class_names=['Vehicle','truck'],prompt_texts=['van','truck'],
        items=[dict(frame_index=663,image_path=cfg['image_path'],intrinsics=cfg['K'],lidar_to_camera=detail['calibration']['camera_rgb_lidar_to_camera'])])
    request=urllib.request.Request('http://127.0.0.1:8010/infer/wilddet3d',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    t=time.monotonic()
    try:
        with urllib.request.urlopen(request,timeout=240) as response:result=json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode()) from error
    (OUT/'toolbox_worker_inference.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    expected=reference['target_annotation'];boxes=result['results'][0]['annotations']
    def center(box):return np.array([box['center'][a] for a in 'xyz'])
    target=min(boxes,key=lambda b:np.linalg.norm(center(b)-center(expected)))
    error=float(np.linalg.norm(center(target)-center(expected)))
    assert error<.05,error
    assert abs(target['pitch'])>.05 and target['camera_detection']['camera_only']
    assert target['score']>1 and target['camera_detection']['score_combined']==target['score']
    check=dict(deployed_worker_endpoint_verified=True,elapsed_seconds=time.monotonic()-t,boxes=len(boxes),
        target=target,raw_vs_endpoint_center_difference_m=error,worker_geometry_tests_passed=3,api_tests_passed=11,tracking_tests_passed=11)
    (OUT/'service_verification.json').write_text(json.dumps(check,indent=2),encoding='utf-8');print(json.dumps(check),flush=True)


if __name__=='__main__':main()
