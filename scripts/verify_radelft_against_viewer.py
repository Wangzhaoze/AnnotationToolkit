"""Run inside ADDataViewer's existing image to compare independently deployed adapters."""
from pathlib import Path
import json
import numpy as np
from addataviewer.datasets.radelft import RaDelftScene

scene=RaDelftScene(Path('/datasets/RaDelft/Scene6'))
inputs=json.loads(Path('/toolbox/storage/cache/radelft/verification_inputs.json').read_text())
rows=[]
for item in inputs:
    i=item['frame'];f=scene.frame(i)
    path=Path('/toolbox/storage/cache')/Path(item['path']).relative_to('/workspace/storage/cache')
    points=np.load(path);reference=f.point_clouds['rslidar'].points
    assert len(points)==len(reference)
    point_error=float(np.linalg.norm(points[:,:3]-reference,axis=1).max())
    effective=np.array(item['calibration']['camera_rgb_lidar_to_camera']);expected=np.linalg.inv(f.sensor_poses['camera_left'])
    transform_error=float(abs(effective-expected).max())
    K=scene.calibration.cameras['camera_left'].intrinsic_matrix
    cp=points[:,:3]@effective[:3,:3].T+effective[:3,3];rp=reference@expected[:3,:3].T+expected[:3,3]
    uv=cp@K.T;rv=rp@K.T;good=(cp[:,2]>1)&(abs(uv[:,:2]/uv[:,2:3]).max(axis=1)<5000)
    error=np.linalg.norm(uv[good,:2]/uv[good,2:3]-rv[good,:2]/rv[good,2:3],axis=1)
    assert point_error<.0001 and transform_error<1e-9 and np.quantile(error,.999)<.001
    rows.append(dict(frame=i,points=len(points),max_point_difference_m=point_error,max_effective_transform_difference=transform_error,
        projection_difference_p999_px=float(np.quantile(error,.999))))
result=dict(status='passed',calibration_id=scene.calibration.calibration_id,scope='Cross-application numerical agreement only, not physical accuracy',frames=rows)
Path('/validation/integration_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
