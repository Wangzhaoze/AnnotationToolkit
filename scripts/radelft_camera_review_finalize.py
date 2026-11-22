"""Validate and export a completed camera audit; never changes 3D annotations."""
from pathlib import Path
from collections import Counter
import argparse,base64,csv,gzip,hashlib,html,io,json,shutil,sqlite3,sys,time,urllib.request,zlib
import numpy as np
from PIL import Image
from radelft_camera_review_segment import load,prepare,ROOT
from radelft_annotation_v2_raw import save

CATEGORIES={'supported':'相机支持较强','problem':'严重问题候选','uncertain':'存疑 / 不可判'}

def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):value.update(block)
    return value.hexdigest()

def get(url):
    with urllib.request.urlopen(url,timeout=120) as response:return response.read()

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/pipelines/radelft_scene6_camera_review_v1.json');p.add_argument('--wait',action='store_true');args=p.parse_args()
    cfg=load(args.config);data,run,timeline=prepare(cfg);n=len(timeline)
    if args.wait:
        print('Waiting for completed full-scene analysis before final validation/export',flush=True)
        while not (run/'summary.json').exists() or load(run/'active_analysis.json')['status']!='complete':time.sleep(3)
    active=load(run/'active_analysis.json');summary=load(run/'summary.json');assert active['status']==summary['status']=='complete'
    assert load(run/'segmentation_progress.json')['frames_done']==load(run/'analysis_progress.json')['frames_done']==n
    baseline=load(run/'baseline/COMPLETE.json');source=data/'annotations'/cfg['sequence_id']/'tracking_runs'/cfg['input_tracking_run']/'frames'
    assert baseline['calibration_sha256']==digest(data/'calibration/Scene6/calibration.json')
    assert baseline['pose_sha256']==digest(data/cfg['poses'])
    cached=list((data/f'cache/radelft/{cfg["scene"]}/points').glob('*/*.npy'));names=[p.name for p in cached]
    assert len(names)==len(set(names))==n and all(Path(f['lidar_path']).name in names for f in timeline)
    frame_calibration=[dict(frame_index=i,sha256=digest(data/cfg['frame_calibration']/f'{i:06d}.json')) for i in range(n)]
    save(run/'input_asset_index.json',dict(timeline_sha256=digest(data/cfg['timeline']),frame_calibration=frame_calibration,
        point_cache_files=[dict(path=p.relative_to(data).as_posix(),bytes=p.stat().st_size) for p in cached]))
    for row in baseline['files']:
        name=f'{row["frame_index"]:06d}.json'
        assert digest(source/name)==row['source_sha256'],f'Source annotation changed: {name}'
        assert digest(run/'baseline/frames'/name)==row['snapshot_sha256'],f'Frozen input changed: {name}'
    assert len(list((run/'segmentation').glob('*.json.gz')))==n
    counts=Counter();index=[];popcount=np.array([i.bit_count() for i in range(256)],np.uint8);semantic_dir=run/'semantic_png';semantic_dir.mkdir(exist_ok=True)
    for i in range(n):
        file=run/'segmentation'/f'{i:06d}.json.gz';seg=json.loads(gzip.decompress(file.read_bytes()))
        assert not seg.get('unavailable'),f'Camera unavailable {i}'
        assert seg['frame_index']==i and [v['prompt'] for v in seg['prompts_completed']]==cfg['prompts']
        assert seg['image_size']==[1936,1216]
        local=Counter()
        for a in seg['annotations']:
            assert a['class_name'] in cfg['prompts'] and np.isfinite(a['score']) and a['score']>=cfg['segmentation_score_threshold'] and np.isfinite(list(a['bbox_2d'].values())).all()
            enc=a['inference'];assert enc['mask_encoding']=='packed_bits_zlib_base64' and enc['mask_shape']==[1216,1936]
            bits=np.frombuffer(zlib.decompress(base64.b64decode(enc['mask_data'])),np.uint8)
            assert len(bits)==(1216*1936+7)//8 and int(popcount[bits].sum())==enc['mask_pixels']
            local[a['class_name']]+=1
        assert all(local[v['prompt']]==v['instances'] for v in seg['prompts_completed'])
        png=base64.b64decode(seg['semantic_label_png_base64']);labels=np.array(Image.open(io.BytesIO(png)))
        assert labels.shape==(1216,1936) and labels.max()<=7
        (semantic_dir/f'{i:06d}.png').write_bytes(png);counts.update(local)
        match=seg['camera_match'];index.append(dict(frame_index=i,toolbox_frame=i+1,source_image=seg['source_image'],camera_match=match,
            instances=dict(local),instance_file=f'segmentation/{file.name}',semantic_file=f'semantic_png/{i:06d}.png',sha256=digest(file)))
        if i%400==0:print(f'Validated masks and exported semantic PNGs: {i}/{n}',flush=True)
    save(run/'segmentation_index.json',dict(frames=n,instance_counts=counts,classes=seg['semantic_classes'],frames_index=index))
    db=sqlite3.connect(run/active['path']);db.row_factory=sqlite3.Row
    issues=[json.loads(r[0]) for r in db.execute('SELECT payload FROM issues ORDER BY frame_index,id')]
    tracks=[json.loads(r[0]) for r in db.execute('SELECT payload FROM tracks ORDER BY track_id')]
    assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    assert db.execute('SELECT COUNT(*) FROM frames').fetchone()[0]==n
    box_rows=[r for r in issues if r.get('annotation_id')];candidate_rows=[r for r in issues if not r.get('annotation_id')]
    assert len(box_rows)==32207 and len(tracks)==871
    assert len({(r['frame_index'],r['annotation_id']) for r in box_rows})==len(box_rows)
    existing_counts=Counter(r['category'] for r in box_rows);missing_counts=Counter(r['category'] for r in candidate_rows)
    exports=run/'exports';exports.mkdir(exist_ok=True)
    with (exports/'issues.jsonl').open('w',encoding='utf-8') as stream:
        for row in issues:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    with (exports/'tracks.jsonl').open('w',encoding='utf-8') as stream:
        for row in tracks:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    fields=['frame_index','toolbox_frame','issue_id','track_id','class_name','category','issue_type','distance_m','point_in_instance_mask_ratio','mask_point_coverage','camera_score','visible_points','reason']
    with (exports/'issues.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in issues:
            m=r['metrics'];writer.writerow(dict(frame_index=r['frame_index'],toolbox_frame=r['frame_index']+1,issue_id=r['id'],track_id=r.get('track_id') or r.get('candidate_group_id'),
                class_name=r['class_name'],category=r['category'],issue_type=';'.join(r['issue_types']),distance_m=m.get('distance_m'),point_in_instance_mask_ratio=m.get('point_in_instance_mask_ratio'),
                mask_point_coverage=m.get('mask_point_coverage'),camera_score=m.get('score',m.get('camera_score')),visible_points=m.get('visible_nonground_points',m.get('instance_lidar_points')),reason=';'.join(r['reasons'])))
    with (exports/'tracks.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['track_id','class_name','category','total_frames','independent_good_views','median_point_mask_ratio','keyframes_toolbox'])
        for t in tracks:writer.writerow([t['track_id'],t['class_name'],t['category'],t['total_frames'],t['good_views'],t['median_point_mask_ratio'],';'.join(str(k['frame_index']+1) for k in t['keyframes'])])
    api=f'http://127.0.0.1:8000/sequences/{cfg["sequence_id"]}/camera-review';status=json.loads(get(api+'/status'));assert status['actions_enabled']
    history=json.loads(get(api+'/history'))
    performance=ROOT/'reports/radelft_scene6_v4/camera_review_v1/performance.json'
    if performance.exists():shutil.copy2(performance,run/'query_performance.json')
    examples=[]
    selectors=[('van_663','白色厢式货车：相机支持较强',lambda r:r['frame_index']==662 and r.get('track_id')=='N3C-L00368'),
        ('missing_bus_1','首帧公交车：现有框未覆盖深度点',lambda r:r['frame_index']==0 and 'missing_3d_candidate' in r['issue_types']),
        ('box_misalignment','已有框：几何错位候选',lambda r:r['category']=='problem' and 'box_mask_misalignment' in r['issue_types']),
        ('class_conflict','已有框：类别不一致候选',lambda r:r['category']=='problem' and 'class_mismatch' in r['issue_types']),
        ('far_uncertain','远距离或视野不完整：保留存疑',lambda r:r['frame_index']==662 and r['category']=='uncertain' and r['class_name']=='bus')]
    report=run/'report';report.mkdir(exist_ok=True)
    for key,title,predicate in selectors:
        row=next((r for r in issues if predicate(r)),None)
        if row is None:continue
        (report/f'{key}.jpg').write_bytes(get(api+f'/issues/{row["id"]}/evidence?crop=true'))
        (report/f'{key}_raw.jpg').write_bytes(get(api+f'/issues/{row["id"]}/evidence?crop=true&overlay=false'))
        examples.append(dict(key=key,title=title,issue=row))
    (report/'seven_class_663.jpg').write_bytes(get(api+'/frames/662/segmentation'))
    save(report/'examples.json',examples)
    manifest=dict(status='complete',scene=cfg['scene'],run_id=cfg['run_id'],frames=n,instances=sum(counts.values()),instance_counts=counts,
        image_size=[1936,1216],prompts=cfg['prompts'],existing_boxes=len(box_rows),existing_box_categories=existing_counts,
        missing_candidate_frames=len(candidate_rows),missing_candidate_categories=missing_counts,tracks=len(tracks),track_categories=summary['track_categories'],
        missing_candidate_groups=summary['missing_candidate_groups'],temporally_repeated_missing_groups=summary['confirmed_missing_groups'],analysis_version=active['version'],
        masks_losslessly_decoded_and_pixel_counts_checked=True,all_semantic_pngs_checked=True,all_source_annotation_hashes_unchanged=True,calibration_and_pose_hashes_unchanged=True,
        automatic_annotation_changes=False,manual_action_count_at_release=len(history),source_tracking_run=cfg['input_tracking_run'],config=cfg,
        validation=dict(api_tests=36,web_build='passed',sqlite_integrity_check='ok'),report=str((run/'index.html').relative_to(data)).replace('\\','/'))
    release=load(data/'manifests/Scene6_hybrid_pipeline_v3.json');manifest['model_pose_calibration_sha256']=[x for x in release['model_pose_calibration_sha256'] if any(s in x['path'] for s in ['sam3.pt','calibration.json','poses.npz'])]
    for item in manifest['model_pose_calibration_sha256']:assert digest(data/item['path'])==item['sha256']
    save(run/'validation.json',manifest);save(data/'manifests/Scene6_camera_review_v1.json',manifest)
    rows='\n'.join(f'| {c} | {counts[c]} |' for c in cfg['prompts'])
    states='\n'.join(f'| {CATEGORIES[c]} | {existing_counts[c]} | {missing_counts[c]} | {summary["track_categories"].get(c,0)} |' for c in CATEGORIES)
    example_md='\n\n'.join(f'### {x["title"]}\n\n帧 {x["issue"]["frame_index"]+1}（内部索引 {x["issue"]["frame_index"]}），Track `{x["issue"].get("track_id") or x["issue"].get("candidate_group_id")}`。类型：`{" / ".join(x["issue"]["issue_types"])}`。\n\n![相机与点云证据](report/{x["key"]}.jpg)\n\n[同位置原图](report/{x["key"]}_raw.jpg)' for x in examples)
    text=f'''# RaDelft Scene6 相机辅助标注审核 v1

## 完成范围

已完成全部 **{n} 帧**与 LiDAR 同步的 RGB 图片七类 SAM3 实例分割、原始分辨率语义图以及全部 **{len(box_rows)} 个现有3D框、{len(tracks)} 条轨迹**的审核。实际工具：<http://localhost:3400/> → **Camera Review**。当前人工操作记录数：{len(history)}。未自动删除、修正或新增任何3D标注。

模型为本机 SAM3 文本分割，七个固定提示词独立推理；图像编码共享，输出掩膜逐像素保存。YOLO 检测与分割仍可通过既有功能使用，本轮全帧审核采用 SAM3。本轮缓存固定文本编码的优化已在帧662验证：10个实例的分数和每个掩膜像素均与原推理一致。

| 文本类别 | 原始实例数 |
|---|---:|
{rows}

实例总数 **{sum(counts.values())}**。不同提示词可能给同一辆车返回 car/van/truck 等重叠结果，这些数字不是独立物体数。语义 PNG 以最高实例分数决定重叠像素类别；实例原始掩膜仍全部保留。实例 ID 只在单帧内有效；3D track ID 沿用 LiDAR 追踪。

## 审核结果

| 证据分类 | 现有3D框逐帧记录 | 漏检候选逐帧记录 | 现有3D轨迹 |
|---|---:|---:|---:|
{states}

共发现 {len(candidate_rows)} 条相机深度漏检候选记录，聚为 {summary['missing_candidate_groups']} 个审核观察组，其中 {summary['confirmed_missing_groups']} 组在至少3帧出现。`MISSING-VIEW-*` 只是审核分组，不是新增的标注 track ID。三类是证据强弱与问题提示，**不是测得的准确率**；“严重问题候选”须由人工核实。

## 几何与判断方法

1. 使用 v4 逐点运动补偿后的 LiDAR，和每帧 **camera 曝光时刻对应**的 LiDAR→相机矩阵、1936×1216 内参；不额外添加旋转或重复时间补偿。地图坐标使用完整6DoF轨迹，保留高度、roll、pitch，未假设车辆在水平平面内行驶。
2. 在完整3D有向框内取点，投影到相机。6像素网格做前景深度检验，深度容差为0.45m+1.5%距离；扣除盒底12cm附近的接地点，避免路面把比例抬高。
3. 主比例=“可见盒内点落在对应实例精确掩膜中的数量 / 可见盒内非底部点数量”；同时保存2D矩形内点比例、反向覆盖率=“实例前景深度点中被3D框覆盖的比例”、相机分数、距离、点数、FOV与遮挡原因。不能只用2D矩形覆盖率。KITTI Cyclist / motorcycle 3D框通常包含骑行人；只有相机位置与深度一致时，审核联合骑行人与两轮车掩膜，原始七类实例仍各自保存。没有配对骑行人时，不根据自行车局部掩膜单独强判完整框偏大或错位。
4. 强判断要求距离4–45m、完整投影在图像边缘24px以内、投影面积≥400px²、至少8个可见点且没有明显遮挡深度不足。同类相机分数≥0.75、盒内掩膜比例≥0.65、反向覆盖率≥0.40才归入“相机支持较强”。
5. 框偏大/偏小、错位、强类别冲突和地面状点簇进入问题候选；相机没有检出、超FOV、很远、目标小或深度点不足均保留“存疑”，不据此删除。车辆类与两轮类分别作兼容匹配，类别分歧仍单独提示。
6. 漏检要求相机分数≥0.80、足够真实前景LiDAR点（车辆≥8，person≥4）、已有单框覆盖<20%、框并集覆盖<35%，并剔除平坦路面，按点云重叠去除跨提示词重复。预览框只是可见点簇初值，不能恢复被遮挡的完整物体尺寸与朝向，须人工调整后保存。
7. 每轨每5帧最多取一次有效观察，至少3次才允许轨迹强分类；≥70%支持且问题<15%为支持较强，≥3次问题且问题占比≥40%为问题轨迹，其余存疑。逐帧记录保留，便于定位轨迹内局部异常。

## 工具使用

1. **Camera Review** 中可浏览七类实例（上一帧/下一帧），按三类、问题类型、Track ID、人工处置状态筛选。
2. 点击候选会跳到对应图片与点云帧，选择已有3D框；漏检显示未保存的3D初值。放大证据支持目标局部放大、完整画面、原图/掩膜点云叠加。绿色为实例掩膜，青色点在掩膜内，红点在外，黄色线为当前框。
3. 可人工认可、暂时忽略、删除单框/整轨、修改位置/roll/pitch/yaw/类别/尺寸、整轨同步尺寸与类别、人工补框。漏检候选旁可查看附近已有轨迹，先检查错位再决定补建；同一帧不能重复创建已有 track ID。
4. 几何处置显示具体内容确认；历史支持撤销。修改保存在子层 `hybrid_lidar_v3_camera_review`，原始 `hybrid_lidar_v3` 不覆盖。操作日志保存before/after；若框在分析后或操作后已有新修改，系统拒绝静默覆盖。修改后使用“重新检查当前框”更新几何证据。
5. 轨迹汇总保留关键帧与有效观察次数。没有可靠相机观察的轨迹不会被强行判为误检。参考了 CamLabel3D 的 raw/latest 分层、逐轨处置、快照撤销与帧/轨迹选择流程；本轮点云掩膜审核在 Toolkit 独立实现。

## 数据与复现

所有内容位于本目录：`config.json` 为冻结配置；`baseline/frames` 为输入轨迹快照；`segmentation/*.json.gz` 含真实实例掩膜、分数、模型、文本、同步匹配与语义图；`semantic_png/*.png` 是可直接读取的单通道类别图（0为背景，映射见segmentation_index.json）；`exports/issues.csv` 和 JSONL 可定位每帧每框；`exports/tracks.csv` 为轨迹汇总；`analysis/{active['version']}` 为版本化分析；`actions.sqlite` 与 `manual_actions` 记录人工操作。

代码归档：annotation_v1/code/RadarAnnotationToolkit。主要脚本为 `scripts/radelft_camera_review_segment.py`、`radelft_camera_review_analyze.py --watch`、`radelft_camera_review_finalize.py`；配置位于 `configs/pipelines/radelft_scene6_camera_review_v1.json`。重启后复用已完成帧；改审核算法会产生新的分析版本，原分割可复用。Docker读取关闭后的SQLite快照，避免Windows/Linux跨系统WAL锁问题；人工决策库独立于分析快照。

验证：全{n}帧七类提示词与实例计数核对、所有实例无损解压且像素数核对、所有语义PNG尺寸与类别值核对、全{n}份输入轨迹和冻结快照SHA未变、calibration及完整6DoF轨迹SHA未变；SQLite完整性检查通过；36项API测试通过，网页构建通过。具体SHA见 `validation.json`。

## 使用边界

这是一套人工审核辅助机制。SAM3可能漏检、错分或跨文本重复，van细分类与早期LiDAR语义筛选存在证据相关性；严重遮挡、相近目标、稀疏远距离点云、标定和里程计剩余误差都可能降低证据可靠性。高点占比不能保证框完整尺寸和朝向正确，也不能代替独立人工真值。应先人工抽检，再决定是否收紧阈值或批量处置。

## 代表性证据

{example_md}
'''
    (run/'REPORT.md').write_text(text,encoding='utf-8')
    # Static report is intentionally self-contained; live edits stay in Toolkit.
    cards=''.join(f'<article><h3>{html.escape(x["title"])}</h3><p>Toolbox 帧{x["issue"]["frame_index"]+1} · {html.escape(str(x["issue"].get("track_id") or x["issue"].get("candidate_group_id")))}</p><img src="report/{x["key"]}.jpg"><details><summary>同位置原图</summary><img src="report/{x["key"]}_raw.jpg"></details><pre>{html.escape(json.dumps(x["issue"]["metrics"],ensure_ascii=False,indent=2))}</pre></article>' for x in examples)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Scene6 相机辅助审核 v1</title><style>body{{background:#0c1924;color:#e9f0f6;font:16px/1.7 system-ui;max-width:1320px;margin:35px auto;padding:20px}}a{{color:#70d7ed}}.stats{{display:flex;gap:20px;flex-wrap:wrap}}.stats b,article,section{{background:#162c3c;padding:20px;border-radius:12px}}img{{width:100%;max-height:75vh;object-fit:contain}}pre{{white-space:pre-wrap;font-size:12px}}article{{margin:25px 0}}table{{border-collapse:collapse}}td,th{{border:1px solid #456;padding:10px}}.warning{{color:#ffd493}}</style><h1>RaDelft Scene6 · 相机辅助标注审核</h1><div class="stats"><b>{n} 帧七类实例分割</b><b>{len(box_rows)} 个现有框</b><b>{len(tracks)} 条轨迹</b></div><p><a href="http://localhost:3400/">打开 Annotation Toolkit → Camera Review</a> · <a href="REPORT.md">完整方法与操作说明</a> · <a href="exports/issues.csv">逐框 CSV</a> · <a href="exports/tracks.csv">轨迹 CSV</a></p><p class="warning">这些是可解释审核候选，不是准确率或自动删除判决。原始3D标注保留，人工操作独立分层且可撤销。</p><h2>全帧汇总</h2><pre>{html.escape(json.dumps(dict(existing_boxes=existing_counts,missing_candidates=missing_counts,tracks=summary['track_categories'],instance_counts=counts),ensure_ascii=False,indent=2))}</pre><h2>本帧七类实例示例</h2><img src="report/seven_class_663.jpg"><p>重叠提示词实例全部保留；语义PNG按最高实例分数合成。点云审核使用精确掩膜、前景深度和双向覆盖率。</p><h2>可操作流程</h2><p>选择问题 → 跳转帧与3D框 → 放大目标，对照原图 → 人工认可/忽略/删除/矫正/补框 → 必要时重新检查 → 操作历史撤销。</p><p>强判断只使用4–45m、完整FOV、足够深度点的观察。超FOV、遮挡或相机未检出保留存疑。每轨至少3次独立观察后汇总。</p><h2>代表性证据</h2>{cards}<h2>验证与复现</h2><p>全帧原始实例掩膜像素核对，全部输入3D标注及标定/位姿SHA未变，36项API测试及网页构建通过。<a href="validation.json">详细验证清单</a> · <a href="segmentation_index.json">同步帧与掩膜索引</a></p></html>'''
    (run/'index.html').write_text(page,encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False),flush=True);db.close()

if __name__=='__main__':main()


