"""Verify delivered videos, record live viewer checks, and release v2 artifacts."""
import json,hashlib,shutil,subprocess
from pathlib import Path
import imageio_ffmpeg
from radelft_annotation_v2_raw import ROOT,DATA,RUN,save,request,SID
from radelft_annotation_v2_track import OUT,TRACK,RUN_ID

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    result=json.loads((OUT/'COMPLETE.json').read_text());validation=json.loads((OUT/'validation.json').read_text())
    expected={'all_2793_camera_lidar.mp4':2793,'van_bus_0580_0779.mp4':200,'motorcycle_review.mp4':result['motor_range'][1]-result['motor_range'][0]+1}
    media=[]
    for name,frames in expected.items():
        path=OUT/name;n,seconds=imageio_ffmpeg.count_frames_and_secs(str(path));assert n==frames,(name,n,frames)
        assert abs(seconds-frames/10)<.11
        media.append(dict(path=path.relative_to(DATA).as_posix(),frames=n,seconds=seconds,bytes=path.stat().st_size,sha256=sha(path)))
    screenshot=ROOT/'reports/radelft_scene6_v4/annotation_v2/toolkit_van_v2.jpg';assert screenshot.is_file();shutil.copy2(screenshot,OUT/screenshot.name)
    current=request(f'http://127.0.0.1:8000/sequences/{SID}/frames/662')['annotations']
    van=next(b for b in current if b['track_id']=='V2C-L00368');assert van['class_name']=='van' and van['source_stage']=='detected'
    sources={}
    for layer in ('current','detections','legacy_detections','previous_tracks'):
        sources[layer]=len(request(f'http://127.0.0.1:8000/sequences/{SID}/frames/662?annotation_layer={layer}')['annotations'])
    quality=dict(review_status='automatic_unreviewed',frame_index=662,toolbox_display_frame=663,
        confirmed_example=dict(track_id='V2C-L00368',class_name='van',source_score=van['score'],real_observations=24,geometry_source='LiDAR'),
        known_issues=[dict(track_id='V2C-L00360',frame_index=662,issue='Camera review shows parked van/fleet geometry on the left labelled bus; subtype and extent require review.'),
                      dict(issue='Some automatically detected boxes are oversized; no human ground truth available for precision/recall or 3D IoU accuracy.')],
        live_viewer=dict(url='http://localhost:3300/',frame_index=662,selected_track_id='V2C-L00368',
            sources_checked=sources,continuous_playback_observed_frames=[662,785],score_filter=.5,screenshot=screenshot.name))
    save(OUT/'quality_review.json',quality)
    page=(OUT/'index.html').read_text(encoding='utf-8')
    if 'id="toolkit-verification"' not in page:
        section='<section id="toolkit-verification"><h2>实际 Toolkit 核验</h2><p>停在Toolbox第663帧，右侧白色van为V2C-L00368。已核验新旧层切换和连续播放。<b>左侧V2C-L00360仍把van/车群误判为bus，部分框偏大；自动候选需要人工审核。</b> <a href="quality_review.json">已知问题和实际接口核验</a></p><img src="toolkit_van_v2.jpg"></section>'
        page=page.replace('<h2>轨迹</h2>',section+'<h2>轨迹</h2>');(OUT/'index.html').write_text(page,encoding='utf-8')
        with (OUT/'README.zh-CN.md').open('a',encoding='utf-8') as f:f.write('\n实际Toolkit已核验并停在第663帧，选中V2C-L00368；新旧图层切换及连续播放通过。已知问题：第662帧左侧V2C-L00360将van/车群误判bus，部分框偏大。参见quality_review.json。所有结果为自动候选，需要人工审核。\n')
    sealed=json.loads((RUN/'SEALED.json').read_text());image_id=subprocess.check_output(['docker','image','inspect','radarannotationtoolkit-worker-base:latest','--format','{{.Id}}'],cwd=ROOT,text=True).strip()
    release=dict(status='complete',scene='Scene6',frames=2793,singleframe_boxes=sum(sealed['class_counts'].values()),singleframe_class_counts=sealed['class_counts'],
        track_counts=validation['track_counts'],tracked_boxes=sum(validation['class_counts'].values()),tracking_run_id=RUN_ID,
        detection_run=RUN.relative_to(DATA).as_posix(),tracking_layer=TRACK.relative_to(DATA).as_posix(),report=(OUT/'index.html').relative_to(DATA).as_posix(),
        backup=sealed['backup'],backup_sha256=sealed['backup_sha256'],media=media,worker_image_id=image_id,viewer_check=quality['live_viewer'],
        review_status='automatic_unreviewed',known_issues='tracking/Scene6/commercial_motor_v2/quality_review.json',
        tests=dict(worker_core=11,new_v2=4,api=12,web_build='passed'),validation=validation)
    save(DATA/'manifests/Scene6_nuscenes32_annotation_v2.json',release);save(OUT/'release.json',release)
    print(json.dumps(dict(status='complete',singleframe_boxes=release['singleframe_boxes'],track_counts=release['track_counts'],tracked_boxes=release['tracked_boxes'],videos=media)),flush=True)

if __name__=='__main__':main()
