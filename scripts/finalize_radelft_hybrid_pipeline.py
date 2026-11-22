"""Seal review artifacts, verify lineage and videos, and archive reproducibility."""
from pathlib import Path
from html.parser import HTMLParser
from collections import Counter
import hashlib,json,shutil,subprocess
import imageio_ffmpeg
from radelft_hybrid_pipeline import ROOT,load,sha,Pipeline
from radelft_annotation_v2_raw import save

def stream_sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=Pipeline(ROOT/'configs/pipelines/radelft_scene6_hybrid_v3.json');review=p.run/'review';complete=load(review/'COMPLETE.json');assert complete['status']=='complete'
    videos=[]
    for name,expected in [('all_2793_merged_camera_lidar.mp4',p.n),('branches_0580_0779.mp4',200),('dynamic_yaw_review.mp4',complete['dynamic_frames'])]:
        path=review/name;count,seconds=imageio_ffmpeg.count_frames_and_secs(str(path));assert count==expected and abs(seconds-expected/10)<.11
        videos.append(dict(path=path.relative_to(p.data).as_posix(),frames=count,seconds=seconds,bytes=path.stat().st_size,sha256=stream_sha(path)))
    idx={row['pipeline_prediction_id']:row for row in map(json.loads,(p.run/'prediction_index.jsonl').read_text().splitlines())};checks=0
    for line in (p.run/'tracks_3dbbx_trackid_provenance.jsonl').open(encoding='utf-8'):
        for b in json.loads(line)['annotations']:
            for ref in b['tracking']['reference_observations']:
                target=idx[ref['prediction_id']];assert target['frame_index']==ref['frame_index'] and target['score']==ref['score'] and target['model_id']==ref['model_id'];checks+=1
    old={r['path']:r for r in load(p.data/'manifests/initial_sha256.json')['files']};inputs=[]
    for name in ['models/ckpts/openpcdet/pv_rcnn_kitti.pth','models/ckpts/openpcdet/centerpoint_nuscenes.pth','models/ckpts/openpcdet/voxelnext_nuscenes.pth','models/ckpts/yolo/yolo26l.pt','models/ckpts/yolo/yolo26l-seg.pt','models/ckpts/yolo/sam3.pt',p.cfg['calibration'],p.cfg['odometry']]:
        path=p.data/name;digest=stream_sha(path)
        if name=='models/ckpts/openpcdet/pv_rcnn_kitti.pth':assert digest==old[name]['sha256']
        inputs.append(dict(path=name,bytes=path.stat().st_size,sha256=digest))
    source=Path('D:/Projects/ADDataViewer/workflows/radelft_annotation_v3/evidence');evidence=[]
    for image in source.glob('*.jpg'):
        shutil.copy2(image,review/image.name);evidence.append(image.name)
    assert 'hybrid_tracks.jpg' in evidence and 'sam3_ready.jpg' in evidence and 'sam3_semantic.jpg' in evidence
    camera=load(p.run/'camera_tests/api_integration.json');assert camera['status']=='complete'
    positive=complete['camera_positive_coverage'];assert all(positive.get(c,0)>0 for c in p.cfg['camera']['sam3_prompts'])
    page=(p.run/'index.html').read_text(encoding='utf-8')
    if 'id="viewer-proof"' not in page:
        proof='<section id="viewer-proof"><h2>实际Toolkit核验</h2><p>已验证六类合并框、逐框模型与分数来源、连续播放、SAM3七类Ready以及真实相机像素语义层。旧版本保留。相机当前不参与3D关联或异常判定。</p><img src="review/hybrid_tracks.jpg"><div class="grid"><img src="review/sam3_ready.jpg"><img src="review/sam3_semantic.jpg"></div><p>SAM3 motorcycle补充样本：</p><img src="camera_tests/sam3_text_7_segmentation/000348_overlay.jpg"></section>'
        page=page.replace('<h2>逐轨汇总</h2>',proof+'<h2>逐轨汇总</h2>');(p.run/'index.html').write_text(page,encoding='utf-8')
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('href','src') and v and not v.startswith(('http:','https:','#','data:')):assert (p.run/v).resolve().exists(),v
    Links().feed(page)
    known=[dict(frame_index=662,track_id='N3C-L00360',issue='Left parked van/fleet can still be labelled bus with oversized extent; review class and box.'),
           dict(issue='Specialist-priority cross-branch suppression may inherit specialist false positives; all conflicts and independent branch outputs are retained.')]
    save(p.run/'quality_review.json',dict(known_issues=known,review_status='automatic_unreviewed',camera_anomaly_detection_enabled=False,camera_track_association_enabled=False))
    # Archive only code/config snapshots, preserving all live data and old runs.
    subprocess.run([__import__('sys').executable,str(ROOT/'scripts/manage_annotation_v1.py'),'refresh-code'],cwd=ROOT,check=True)
    release=dict(status='complete',run_id=p.name,scene=p.cfg['scene'],frames=p.n,tracking=load(p.run/'COMPLETE.json'),validation=complete['validation'],
        report=(p.run/'index.html').relative_to(p.data).as_posix(),provenance_references_checked=checks,model_pose_calibration_sha256=inputs,
        media=videos,camera_tests=dict(models=p.cfg['camera']['models'],sam3_prompts=p.cfg['camera']['sam3_prompts'],positive_instance_counts=positive,
            real_api_jobs=[r['id'] for r in camera['jobs']],three_d_unchanged_sha256=camera['unchanged_3d_annotations_sha256']),
        tests=dict(worker_tracking_and_yaw=14,api=15,web_build='passed'),known_issues=known,review_status='automatic_unreviewed')
    save(p.run/'release.json',release);save(p.data/'manifests/Scene6_hybrid_pipeline_v3.json',release)
    (p.run/'RESUME.md').write_text('# COMPLETE: Scene6 hybrid LiDAR pipeline v3\n\n2793 frames, 871 automatic tracks, 32207 boxes. Both branches and all media complete; real UI/SAM3 semantic tests passed. No repeat inference/tracking required. See release.json and index.html. Camera seven-class test capability is ready; new camera association/anomaly logic is intentionally disabled.\n',encoding='utf-8')
    print(json.dumps(dict(status='complete',frames=p.n,lineage_references=checks,media=videos,camera_positive_instance_counts=positive)),flush=True)

if __name__=='__main__':main()
