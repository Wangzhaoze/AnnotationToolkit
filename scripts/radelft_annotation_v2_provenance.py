"""Add exact installed weight/pose/source fingerprints before sealing v2."""
from pathlib import Path
import hashlib,json
from radelft_annotation_v2_raw import ROOT,DATA,RUN,save

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    if (RUN/'SEALED.json').exists():raise ValueError('Do not edit sealed run')
    files=[DATA/'models/ckpts/openpcdet'/n for n in ('centerpoint_nuscenes.pth','voxelnext_nuscenes.pth')]
    files += [DATA/'models/ckpts/yolo/sam3.pt',DATA/'calibration/Scene6/calibration.json',DATA/'odometry/Scene6/lidar_tracking_v1/poses.npz']
    source=[ROOT/'scripts'/n for n in ('radelft_annotation_v2_fuse.py','radelft_annotation_v2_track.py','radelft_van_semantic.py','radelft_van_semantic_worker.py')]
    source += [ROOT/'services/workers/base/openpcdet/app'/n for n in ('main.py','radelft_preprocess.py','voxelnext_support.py')]
    record=json.loads((RUN/'raw_manifest.json').read_text())
    record['reproducibility']=dict(inputs=[dict(path=p.relative_to(DATA).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in files],
        source=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for p in source],
        coordinate_frame='native LiDAR at header timestamp; full SE3 Scene6_lidar_map_v1',camera='rectified image, v4 exposure-specific transform',
        singleframe=True,accumulated_sweeps=1,van_geometry='unaltered selected LiDAR geometry',
        semantic_gate='Skip SAM3 only when both completed raw models lack any score/dimension-eligible van geometry; absent raw results always processed')
    save(RUN/'raw_manifest.json',record);print('Pinned weights, calibration, poses and processing source SHA256',flush=True)

if __name__=='__main__':main()
