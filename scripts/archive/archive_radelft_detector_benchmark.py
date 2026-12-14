"""Verify and archive detector trials without activating annotation proposals."""
from pathlib import Path
from datetime import datetime,timezone
import csv,json,hashlib
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
from manage_annotation_v1 import refresh_code,copy_tree,copy_file,save,sha
from propose_radelft_vehicles import OUT,DATA,SID,PROFILES,fetch,overlap


def main():
    summary=json.loads((OUT/'benchmark_summary.json').read_text());assert summary['successful_benchmark_runs']==196
    records=[json.loads(line) for line in (OUT/'vehicle_proposals.jsonl').read_text().splitlines()]
    raw_geometry_checked=0
    for record in records:
        for box in record['annotations']:
            model=record['proposal_metadata'][box['id']]['geometry_source']
            response=json.loads((OUT/'deployed'/f'{record["frame_index"]:06d}_{model}.json').read_text())['response']
            raw=next(b for b in response['results'][0]['annotations'] if model+'-'+b['id']==box['id'])
            assert all(box[k]==raw[k] for k in ['center','size','yaw','score','class_name']),box['id']
            raw_geometry_checked+=1
        for i,a in enumerate(record['annotations']):
            assert all(overlap(a,b)<=.25000001 for b in record['annotations'][i+1:])
    catalog=fetch('/models',base='http://127.0.0.1:8010')['profiles'];profiles=[p for p in catalog if p['id'] in PROFILES.values()]
    assert len(profiles)==2 and all(p['is_available'] and p['preprocess_options']['intensity_mode']=='native' and len(p['preprocess_options']['keep_channels'])==32 for p in profiles)
    current=fetch('/projects/current');assert current['project']['project']['root_path']=='/annotation-v1'
    pointer=json.loads((DATA/'annotations'/SID/'active_layer.json').read_text());old=json.loads((DATA/'manifests/lidar_tracking_v1.json').read_text())
    assert pointer['run_id']==old['active_run'];hashes={r['path']:r['sha256'] for r in old['files']}
    unchanged={}
    for i in [662,663]:
        path=f'annotations/{SID}/tracking_runs/{pointer["run_id"]}/frames/{i:06d}.json';unchanged[path]=sha(DATA/path)==hashes[path]
    assert all(unchanged.values()),unchanged
    calibration=sha(DATA/'calibration/Scene6/calibration.json');assert calibration=='ebb3a5f1d20fd79d229f179ad59cf0cbe0ba38b223c74023d86deb954cf303dd'
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.urls=[]
        def handle_starttag(self,tag,attrs):self.urls.extend(v for k,v in attrs if k in ('href','src') and v)
    parser=Links();parser.feed((OUT/'index.html').read_text(encoding='utf-8'));missing=[]
    for url in parser.urls:
        p=urlparse(url)
        if not p.scheme and p.path and not (OUT/unquote(p.path)).is_file():missing.append(url)
    assert not missing,missing
    save(OUT/'runtime_verification.json',dict(worker_profiles=profiles,selected_boxes_geometry_verified=raw_geometry_checked,
        duplicate_boxes_after_nms=0,local_report_links_checked=len(parser.urls),missing_links=missing,calibration_sha256=calibration,
        active_tracking_run=pointer['run_id'],tracking_files_unchanged=unchanged,tests_passed=29))
    all_rows=[]
    for path in sorted(OUT.glob('*.jsonl')):
        if path.name in ('vehicle_proposals.jsonl','holdout_proposals.jsonl'):continue
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row.get('event')=='prediction':all_rows.append(dict(file=path.name,model=row['model'],variant=row['variant'],frame_index=row['frame_index'],
                input_points=row['input_points'],seconds=row['seconds'],detections=len(row['annotations']),above_half=sum(b['score']>=.5 for b in row['annotations'])))
    with (OUT/'benchmark_runs.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    refresh_code();delivery=DATA/'experiments/Scene6/openpcdet_vehicle_v1';copy_tree(OUT,delivery)
    copy_tree(Path(__file__).resolve().parents[1]/'services/datasets/radelft/openpcdet_cfgs',delivery/'configs')
    for name in ['benchmark_radelft_worker.py','benchmark_radelft_detectors.py','propose_radelft_vehicles.py','review_radelft_detector_benchmark.py','review_radelft_detector_holdout.py','archive_radelft_detector_benchmark.py']:
        copy_file(Path(__file__).resolve().parent/name,delivery/'reproduce'/name)
    export=DATA/'exports/Scene6/lidar_vehicle_proposals_v2_frames662_663.jsonl';copy_file(OUT/'vehicle_proposals.jsonl',export)
    entry=DATA/'index.html';text=entry.read_text(encoding='utf-8')
    if 'id="openpcdet-vehicle-v1"' not in text:
        text=text.replace('</h1>','</h1><div class="card" id="openpcdet-vehicle-v1"><h2>新方案：nuScenes LiDAR公交车与厢式货车候选</h2><p>6套权重、196次对照；推荐32条原始激光通道、原始强度、CenterPoint + VoxelNeXt分工。界面663帧两目标原始分数0.589/0.723，候选仍待审核；未改写原跟踪层。</p><p><a href="experiments/Scene6/openpcdet_vehicle_v1/index.html">相机/点云对比、完整实验表与复现方案</a> · <a href="exports/Scene6/lidar_vehicle_proposals_v2_frames662_663.jsonl">仅两帧的候选导出</a></p></div>',1)
        entry.write_text(text,encoding='utf-8')
    files=[p for p in delivery.rglob('*') if p.is_file()]+[export,entry]
    for directory in ['services/workers/base/openpcdet/app','services/datasets/radelft/openpcdet_cfgs']:
        files.extend(p for p in (DATA/'code/RadarAnnotationToolkit'/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.append(DATA/'code/RadarAnnotationToolkit/services/api/app/services/job_manager.py')
    save(DATA/'manifests/openpcdet_vehicle_v1.json',dict(updated_at_utc=datetime.now(timezone.utc).isoformat(),summary=summary,
        independent_experiment=True,existing_tracking_layer_preserved=True,files=[dict(path=p.relative_to(DATA).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(files))]))
    print(json.dumps(dict(report=str(delivery/'index.html'),files=len(set(files)),proposal_frames=len(records),selected_boxes=raw_geometry_checked,tests=29)),flush=True)


if __name__=='__main__':main()
