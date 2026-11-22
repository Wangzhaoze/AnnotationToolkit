"""Publish tracking review/code/exports into the user's canonical data bundle."""
from pathlib import Path
import json,subprocess
from datetime import datetime,timezone
from manage_annotation_v1 import copy_tree,copy_file,refresh_code,save,sha

ROOT=Path(__file__).resolve().parents[1];TARGET=Path('D:/Datasets/RaDelft/annotation_v1')
SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a';OUT=ROOT/'reports/radelft_scene6_v4/tracking_v1'


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    validation=load(OUT/'validation.json');video=load(OUT/'video_verification.json');pointer=load(TARGET/'annotations'/SID/'active_layer.json')
    assert validation['frames']==2793 and validation['raw_annotation_files_unchanged']==2793
    assert video['full']['frames']==2793 and video['short']['frames']==100
    assert (OUT/'toolbox_tracking_0610.jpg').is_file() and load(OUT/'live_api_verification.json')['active_run']==pointer['run_id']
    report_entry=OUT/'index.html';report_html=report_entry.read_text(encoding='utf-8')
    if 'id="toolbox-verification"' not in report_html:
        report_html=report_html.replace('<h2>全部2793帧', '<section id="toolbox-verification"><h2>实际Toolbox：第610帧</h2><p>当前独立跟踪层；Show菜单可切换原始检测。连续播放实测约9.5 FPS，选中轨迹ID随帧保持。</p><img src="toolbox_tracking_0610.jpg"><p><a href="toolbox_raw_0610.jpg">同帧原始检测界面</a> · <a href="tracking_browser_verification.json">界面验证记录</a></p></section><h2>全部2793帧',1)
        report_entry.write_text(report_html,encoding='utf-8')
    refresh_code()
    reference=TARGET/'code/CamLabel3D_reference';source=Path('D:/Projects/CamLabel3D');files=['camlabel3d/core/tracking.py','camlabel3d/core/trajectory_compare.py','camlabel3d/core/geometry.py','camlabel3d/core/models.py','camlabel3d/core/postprocess.py']
    for f in files:copy_file(source/f,reference/f)
    save(reference/'reference.json',dict(source_root=str(source),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip(),
        files={f:sha(source/f) for f in files},read_only_reference=True,used='Same-class Hungarian assignment, motion prediction, offline tracklet linking, and 3D extension of trajectory smoothing; camera association costs omitted.'))
    delivery=TARGET/'tracking/Scene6/lidar_only_v1'
    copy_tree(OUT,delivery,predicate=lambda p:not p.name.startswith(('dry_run','pilot_')))
    copy_file(OUT/'lidar_tracks.jsonl',TARGET/'exports/Scene6/lidar_tracks.jsonl')
    copy_file(OUT/'frame_counts.csv',TARGET/'exports/Scene6/tracking_frame_counts.csv')
    report=load(OUT/'tracking_report.json');save(TARGET/'exports/Scene6/track_summary.json',dict(active_run=pointer['run_id'],tracks=report['tracks'],world_frame='Scene6_lidar_map_v1'))
    entry=TARGET/'index.html';text=entry.read_text(encoding='utf-8')
    if 'id="lidar-tracking-update"' not in text:
        text=text.replace('</h1>',f'''</h1><div class="card" id="lidar-tracking-update"><h2>新增：LiDAR-only 全场景离线跟踪</h2><p>2793帧，{validation['tracks']}条轨迹，{validation['boxes']}个框。score&gt;0.5原始检测入轨，固定每条轨迹尺寸，带LiDAR支持的插值与前后回填。静态/动态/待定分类保留，所有自动标注仍待审核。</p><p><a href="tracking/Scene6/lidar_only_v1/index.html">跟踪报告、全长视频与轨迹表</a> · <a href="tracking/Scene6/lidar_only_v1/tracking_comparison_0580_0679.mp4">100帧对比短片</a> · <a href="exports/Scene6/lidar_tracks.jsonl">最新3D框+track ID导出</a> · <a href="http://localhost:3400/">实际Toolbox</a></p><p>Show→3D annotation layer可切换跟踪结果和原始检测。原始检测文件未被覆盖，当前编辑位于新的独立跟踪层。</p></div>''',1)
    text=text.replace('下一步可做相机/LiDAR融合、人工审核及track ID','下一步可做相机/LiDAR融合、人工审核及轨迹修订').replace('track_id保留null。当前为待审核候选','初始检测导出的track_id为空；当前跟踪层已有ID，见上方跟踪入口。当前为待审核候选')
    entry.write_text(text,encoding='utf-8')
    readme=TARGET/'README.zh-CN.md';text=readme.read_text(encoding='utf-8')
    if '## 后续更新：LiDAR-only轨迹标注' not in text:
        text+=f'''\n## 后续更新：LiDAR-only轨迹标注\n\n当前已激活独立跟踪层：`annotations/{SID}/tracking_runs/{pointer['run_id']}/frames`，由`active_layer.json`选择。原`annotations/{SID}/frames`保留初始检测，未改写。最新导出是`exports/Scene6/lidar_tracks.jsonl`；原`lidar_detections.jsonl`继续保留为检测基线。\n\n本次{validation['tracks']}条ID、{validation['boxes']}个框，输入score严格>0.5；位姿为完整三维LiDAR里程计构建的固定本地地图，不是已验证的UTM/ENU真值。完整方法、回填来源、待定运动假设、拒绝原因和全部2793帧视频见`tracking/Scene6/lidar_only_v1/index.html`。\n'''
        readme.write_text(text,encoding='utf-8')
    schema=TARGET/'ANNOTATION_SCHEMA.md';text=schema.read_text(encoding='utf-8')
    text=text.replace('- track_id: null until a separate tracking/review stage assigns persistent identities.','- track_id: null in the frozen detector baseline; persistent IDs are assigned in the active tracking layer described below.')
    text=text.replace('Live editable records: annotations/<sequence_id>/frames/<zero_based_index>.json.','Original detector records: annotations/<sequence_id>/frames/<zero_based_index>.json.\nCurrent editable records resolve through annotations/<sequence_id>/active_layer.json into tracking_runs/<run_id>/frames/.')
    if '## LiDAR-only tracking layer' not in text:text+='''\n## LiDAR-only tracking layer\n\n- track_id: persistent within the active full-scene run. Partial reruns use a distinct range namespace; identities at partial-range boundaries need review.\n- roll/pitch/yaw: radians, local native LiDAR axes, R=Rz(yaw) Ry(pitch) Rx(roll). Sizes remain fixed along each automatic track.\n- world_center / world_rotation_xyzw: same object in the fixed Scene6_lidar_map_v1 map; this is a full 3D local map, not surveyed geodetic truth.\n- motion_state: static, dynamic, uncertain. world_velocity is null when motion is uncertain.\n- tracking.origin: measurement, gap_fill, backfill, forward_fill. A short uncertain track can use an explicitly flagged static-anchor hypothesis for supported fills; it remains uncertain.\n- score_is_detection=false and source_detection_score=null for generated boxes. Their score summarizes observed source scores, not a fresh detector probability.\n- tracking.point_support: current-frame LiDAR return count and surface extents. Every retained output box was checked.\n- Manual edits become source_model=manual, source_stage=manual, track_locked=true and stay in the editable layer. Automatic results are not reviewed ground truth.\n'''
    schema.write_text(text,encoding='utf-8')
    candidates=[entry,readme,schema,TARGET/'annotations'/SID/'active_layer.json',TARGET/'manifests/runtime_verification.json']
    for directory in [TARGET/'code/RadarAnnotationToolkit',reference,delivery,TARGET/'annotations'/SID/'tracking_runs'/pointer['run_id']]:
        candidates.extend(p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    candidates.extend([TARGET/'exports/Scene6/lidar_tracks.jsonl',TARGET/'exports/Scene6/tracking_frame_counts.csv',TARGET/'exports/Scene6/track_summary.json'])
    checks=[dict(path=p.relative_to(TARGET).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(candidates))]
    save(TARGET/'manifests/lidar_tracking_v1.json',dict(updated_at_utc=datetime.now(timezone.utc).isoformat(),active_run=pointer['run_id'],validation=validation,
        camera_used_for_tracking=False,radar_used_for_tracking=False,algorithm='CamLabel3D-derived LiDAR-only offline tracker',
        tests=dict(worker_behavior=11,api_geometry_playback_and_layers=9),files=checks,original_release_manifest_preserved=True))
    print(json.dumps(dict(active_run=pointer['run_id'],tracks=validation['tracks'],boxes=validation['boxes'],files_hashed=len(checks))),flush=True)


if __name__=='__main__':main()
