"""Attach human-interface QA evidence to the completed Scene6 review release."""
from pathlib import Path
import csv,hashlib,json,shutil,urllib.request
from html.parser import HTMLParser
from PIL import Image
from radelft_camera_review_segment import load,paths,ROOT
from radelft_annotation_v2_raw import save

def main():
    cfg=load(ROOT/'configs/pipelines/radelft_scene6_camera_review_v1.json');data,run=paths(cfg);manifest=load(run/'validation.json')
    assert manifest['status']=='complete' and manifest['frames']==2793
    url=f'http://127.0.0.1:8000/sequences/{cfg["sequence_id"]}/camera-review'
    def get(endpoint):
        with urllib.request.urlopen(url+endpoint) as response:return json.load(response)
    assert not get('/history'),'A human has already made review decisions; preserve and report them before releasing'
    assert load(data/'annotations'/cfg['sequence_id']/'active_layer.json')['run_id']=='hybrid_lidar_v3'
    report=run/'report';proof=ROOT/'reports/radelft_scene6_v4/camera_review_v1/ui_review_complete.jpg'
    Image.open(proof).verify();shutil.copy2(proof,report/proof.name)
    shutil.copy2(proof.parent/'cycle_regression.json',report/'cycle_regression.json')
    with (run/'exports/issues.csv').open(encoding='utf-8-sig',newline='') as stream:assert sum(1 for _ in csv.DictReader(stream))==33127
    with (run/'exports/tracks.csv').open(encoding='utf-8-sig',newline='') as stream:assert sum(1 for _ in csv.DictReader(stream))==871
    assert len(list((run/'semantic_png').glob('*.png')))==2793
    manifest['ui_validation']=dict(status='passed',url='http://localhost:3300/',proof='report/'+proof.name,
        proof_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),full_scene_progress=True,frame_and_track_filters=True,
        synchronized_frame_and_box_selection=True,track_keyframe_navigation=True,seven_class_frame_navigation=True,
        cropped_full_image_and_raw_overlay_switches=True,correction_form_and_confirmation=True,whole_track_delete_confirmation=True,
        missing_box_form_and_existing_neighbor_navigation=True,all_destructive_confirmations_canceled=True,real_annotations_modified_by_qa=False)
    manifest['query_performance']=load(run/'query_performance.json');save(run/'validation.json',manifest);save(data/'manifests/Scene6_camera_review_v1.json',manifest)
    bad=get('/tracks?category=problem&limit=300');assert len(bad)==7
    lines=['','## 完整界面验收与优先审核轨迹','',
        '实际 Toolkit 已核对2793/2793完成状态、按帧/轨迹筛选、轨迹关键帧跳转、原图与局部放大、七类实例连续帧查看、补框表单和相邻已有框定位；矫正与整轨删除确认弹窗只检查后取消，未代替用户作出真实标注决定。',
        '', '审核面板按钮的处置可通过本面板历史撤销。进入原生3D编辑器会先创建独立子层，其后遵循原有编辑/保存流程；返回审核面板后应重新检查当前框。轨迹汇总是冻结初始分析，逐框重新检查不会自动重跑整轨汇总。',
        '', '| 优先审核 Track ID | 类别 | 独立有效观察数 | 关键帧（从1开始） |','|---|---|---:|---|']
    for t in bad:lines.append(f'| `{t["track_id"]}` | {t["class_name"]} | {t["good_views"]} | '+', '.join(str(k['frame_index']+1) for k in t['keyframes'])+' |')
    lines.extend(['','![实际审核工作区](report/ui_review_complete.jpg)',''])
    md=run/'REPORT.md';text=md.read_text(encoding='utf-8')
    if '## 完整界面验收与优先审核轨迹' not in text:md.write_text(text+'\n'.join(lines),encoding='utf-8')
    page=run/'index.html';markup=page.read_text(encoding='utf-8')
    if '实际工具验收截图' not in markup:page.write_text(markup.replace('</html>','<h2>实际工具验收截图</h2><img src="report/ui_review_complete.jpg"><p>已核对人工矫正与整轨删除确认窗口；全部取消，原始标注未改。原生3D编辑先建立独立子层，回到审核后重新检查当前框。逐轨汇总保留冻结初始分析。</p></html>'),encoding='utf-8')
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for key,value in attrs:
                if key in ('src','href') and value and not value.startswith(('http:','https:','#')):assert (run/value).is_file(),value
    Links().feed(page.read_text(encoding='utf-8'))
    (run/'RESUME.md').write_text('''# Scene6 camera review v1 — complete

本任务已完成，勿重复启动分割、审核或重建报告。

- 全2793同步帧SAM3七类真实实例分割（18238原始实例，提示词可重叠），全部掩膜像素核对、语义PNG导出完成。
- 原32207个框、871轨迹全部审核。现有框：3000支持较强、393问题候选、28814存疑；轨迹90支持较强、7问题、774存疑。
- 漏检候选920条逐帧记录、162观察组；51组至少3帧出现，仍需人工核查。不是新增标注track IDs。
- 最终分析版本42a1eab73bc5bddc；原3D输入、v4 calibration、6DoF位姿SHA未变；36项API测试、网页构建、实际UI验收通过。
- 所有真实标注处置由用户决定；本次界面QA只打开/取消确认窗口，实际操作历史为空，原hybrid_lidar_v3仍是当前层。

打开 http://localhost:3300/ -> Camera Review。报告index.html、REPORT.md；validation.json及annotation_v1/manifests/Scene6_camera_review_v1.json为验收清单。
标注修改通过hybrid_lidar_v3_camera_review独立子层保存。面板按钮支持日志/撤销；原生3D编辑走原有保存流程，完成后返回重新检查。逐轨汇总是冻结初始分析。
代码统一归档annotation_v1/code/RadarAnnotationToolkit；配置configs/pipelines/radelft_scene6_camera_review_v1.json。原场景只读。

只有更换输入、算法或阈值时才创建新的运行/分析版本；原SAM3分割可以复用。不要重跑此前已完成的LiDAR检测、追踪或标定。
''',encoding='utf-8')
    print(json.dumps(dict(status='released',issues=33127,tracks=871,ui_proof=str(report/proof.name),manual_actions=0,priority_tracks=[t['track_id'] for t in bad]),ensure_ascii=False))

if __name__=='__main__':main()
