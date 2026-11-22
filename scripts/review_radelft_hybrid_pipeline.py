"""Full-scene merged review + independent branch views + provenance export."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from collections import Counter
import json,sys,csv,subprocess,html,time
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
from radelft_hybrid_pipeline import Pipeline,load,sha
from radelft_annotation_v2_raw import save
from review_radelft_annotation_v2 import camera_overlay,corners,COLORS
from tracking.offline import xyz,rotation
ROOT=Path(__file__).resolve().parents[1]
CN=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23);SMALL=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)

def bev(points,rows,w,h,full=False):
    ymin,ymax=-65,65
    if full:xmin=-70;xmax=xmin+(h-1)/(w-1)*(ymax-ymin)
    else:
        xmin,xmax=-15,70;ymax=(w-1)/(h-1)*(xmax-xmin)/2;ymin=-ymax
    def px(p):return np.column_stack([(ymax-p[:,1])/(ymax-ymin)*(w-1),(xmax-p[:,0])/(xmax-xmin)*(h-1)])
    q=px(points[:,:3]);m=(q[:,0]>=0)&(q[:,0]<w)&(q[:,1]>=0)&(q[:,1]<h)&(points[:,2]>-4)&(points[:,2]<6);q=q[m].astype(int)
    a=np.zeros((h,w,3),np.uint8)+np.array([9,17,28],np.uint8);a[q[:,1],q[:,0]]=[85,105,125];image=Image.fromarray(a);d=ImageDraw.Draw(image)
    for b in rows:
        loop=px(corners(b)[[0,1,2,3,0]]);color=COLORS[b['class_name']];d.line([tuple(p) for p in loop],fill=color,width=2)
        p=px(np.array([xyz(b['center'])]))[0]
        if 0<p[0]<w-150 and 10<p[1]<h-20:d.text(tuple(p),b['track_id']+('*' if b['source_stage']!='detected' else ''),font=SMALL,fill=color,stroke_width=1,stroke_fill='#07121f')
    p=px(np.zeros((1,3)))[0];d.ellipse([p[0]-4,p[1]-4,p[0]+4,p[1]+4],fill='white');return image

def encoder(path,w,h,log):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','10','-i','-',
        '-an','-c:v','libx264','-crf','21','-preset','fast','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stderr=log)

def main():
    p=Pipeline(ROOT/'configs/pipelines/radelft_scene6_hybrid_v3.json');report=load(p.run/'report.json');out=p.run/'review';out.mkdir(exist_ok=True);(out/'frames').mkdir(exist_ok=True)
    layer=p.base/'tracking_runs'/p.name;rows=[];branches={b:[] for b in ('pvrcnn_kitti','nuscenes32')};worst=0;heading=[];origin=Counter();classes=Counter()
    export=(p.run/'tracks_3dbbx_trackid_provenance.jsonl').open('w',encoding='utf-8');index=(p.run/'prediction_index.jsonl').open('w',encoding='utf-8')
    for i in range(p.n):
        a=load(layer/'frames'/f'{i:06d}.json')['annotations'];rows.append(a);T=p.pose['T_map_from_lidar'][i]
        for b in a:
            R=T[:3,:3]@rotation(b);observed=Rotation.from_quat(b['world_rotation_xyzw']).as_matrix();err=float(np.max(abs(R-observed)));worst=max(worst,err);assert err<1e-6
            assert b['detection']['model_sources'] and b['tracking']['reference_observations']
            origin[b['tracking']['origin']]+=1;classes[b['class_name']]+=1
            if b['tracking'].get('yaw_smoothing'):heading.append(abs(b['tracking']['yaw_smoothing']['delta_world_yaw_deg']))
        export.write(json.dumps(dict(frame_index=i,timestamp_ns=int(p.pose['timestamps_ns'][i]),annotations=a),allow_nan=False)+'\n')
        for branch in branches:
            branches[branch].append(load(p.run/branch/'tracks'/f'{i:06d}.json')['annotations'])
            for b in load(p.run/branch/'detections'/f'{i:06d}.json')['annotations']:
                d=b['detection'];index.write(json.dumps(dict(pipeline_prediction_id=b['id'],original_prediction_id=d['original_prediction_id'],source_file=d['source_file'],
                    branch=branch,frame_index=i,model_id=d['model_id'],score=b['score'],class_name=b['class_name']),allow_nan=False)+'\n')
    export.close();index.close()
    ys=[t['yaw_smoothing'] for t in report['tracks'] if t.get('yaw_smoothing')]
    validation=dict(frames=p.n,tracks=len(report['tracks']),track_counts=report['track_counts'],box_counts=classes,origins=origin,
        full_se3=True,max_rotation_matrix_roundtrip_error=worst,point_support_checked=True,provenance_on_all_boxes=True,
        heading_smoothed_tracks=len(ys),median_track_p95_before_deg_s=float(np.median([r['before_p95_deg_s'] for r in ys])),
        median_track_p95_after_deg_s=float(np.median([r['after_p95_deg_s'] for r in ys])),max_heading_correction_deg=max(heading),
        note='Heading metrics are median per-track p95 observation angular rates, not a ground-truth accuracy estimate.')
    save(out/'validation.json',validation)
    dynamic=[i for i,rr in enumerate(rows) if any(b['class_name']=='car' and b['motion_state']=='dynamic' and 5<b['center']['x']<30 and abs(b['center']['y'])<6 and abs((b['tracking'].get('yaw_smoothing') or {}).get('delta_world_yaw_deg',0))>6 for b in rr)]
    center=dynamic[len(dynamic)//2] if dynamic else 1600;interval=(max(0,center-50),min(p.n-1,center+49));save(out/'dynamic_clip_range.json',dict(frames=interval,selection='Middle qualifying visible moving-car frame with yaw correction >6deg'))
    logs=[(out/f'{name}.log').open('w') for name in ('all','branches','dynamic')]
    videos=[encoder(out/'all_2793_merged_camera_lidar.mp4',1920,904,logs[0]),encoder(out/'branches_0580_0779.mp4',1920,856,logs[1]),encoder(out/'dynamic_yaw_review.mp4',1920,904,logs[2])]
    sample=set([0,200,348,408,580,610,640,660,662,663,670,680,700,779,1000,1400,1600,2000,2200,2670,p.n-1,center])
    try:
        for i in range(p.n):
            cal=load(p.nu/'calibration'/f'{i:06d}.json');camera=Path(p.timeline[i]['camera']['rgb']['path'].replace('/workspace-data/radelft','D:/Datasets/RaDelft'))
            image=Image.open(camera).convert('RGB');merged=camera_overlay(image,rows[i],cal,True);points=np.load(p.cache[Path(p.timeline[i]['lidar_path']).name])
            full=Image.new('RGB',(1920,904),'#07121f');d=ImageDraw.Draw(full);d.text((12,10),'双路合并：P3 = PV-RCNN / N3C,N3M = nuScenes32 · 虚线/*为补框',font=CN,fill='white')
            full.paste(merged.resize((1280,804)),(0,48));full.paste(bev(points,rows[i],640,804,True),(1280,48))
            d.text((12,865),f'frame {i} / {p.n-1} · Toolbox {i+1} · {len(rows[i])} boxes · 自动待审核 · yaw按轨迹轻度平滑，保留完整3D姿态',font=CN,fill='white')
            videos[0].stdin.write(full.tobytes())
            if interval[0]<=i<=interval[1]:videos[2].stdin.write(full.tobytes())
            if 580<=i<=779:
                canvas=Image.new('RGB',(1920,856),'#07121f');draw=ImageDraw.Draw(canvas)
                for n,(name,rr) in enumerate([('PV-RCNN KITTI',branches['pvrcnn_kitti'][i]),('CenterPoint + VoxelNeXt / 32线',branches['nuscenes32'][i]),('两路合并 / 保留冲突记录',rows[i])]):
                    draw.text((n*640+10,10),name,font=CN,fill='white');v=merged if n==2 else camera_overlay(image,rr,cal,True)
                    canvas.paste(v.resize((640,402)),(n*640,44));canvas.paste(bev(points,rr,640,360),(n*640,446))
                draw.text((12,817),f'frame {i} / Toolbox {i+1} · 独立分支与合并结果 · 所有补框来源可查',font=CN,fill='white');videos[1].stdin.write(canvas.tobytes());canvas.save(out/'frames'/f'{i:06d}.jpg',quality=88)
            if i in sample:full.save(out/f'merged_{i:06d}.jpg',quality=94)
            if i==662:merged.save(out/'camera_000662_full.jpg',quality=96)
            if i%250==0:print('Hybrid review rendered',i,'/',p.n,flush=True)
        for v in videos:v.stdin.close()
        for v in videos:assert v.wait()==0
    finally:
        for v in videos:
            if v.poll() is None:v.terminate()
        for l in logs:l.close()
    fields=['track_id','class_name','motion_state','first_observed_frame','last_observed_frame','supported_observations','output_boxes','global_speed_mps']
    with (p.run/'tracks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(report['tracks'])
    camera=load(p.run/'camera_tests/COMPLETE.json');coverage=Counter()
    for item in (p.run/'camera_tests/sam3_text_7_segmentation').glob('*.json'):
        for row in load(item).get('prompts_completed',[]):coverage[row['prompt']]+=row['instances']
    body=f'''# RaDelft Scene6 双路标注流水线 v3

2793帧全部处理。PV-RCNN KITTI 负责 car、pedestrian、bicycle；CenterPoint+VoxelNeXt nuScenes 以真实原生通道抽32线负责 bus、van、motorcycle。两路分别跟踪、固定稳健尺寸、尺寸异常剔除、地图关联、轨迹平滑、逐帧点云支持和漏检回填。原始单帧结果、独立分支、合并结果和旧v2版本分别保存。

当前结果：{json.dumps(report['track_counts'],ensure_ascii=False)}，共{len(report['tracks'])}条轨迹、{sum(classes.values())}个逐帧框。来源类型：{json.dumps(origin,ensure_ascii=False)}。真实检测输入严格score>0.5；补框分数为轨迹观测分数中位数，source_detection_score=null，不是当前帧检测概率。

本次先验证既有全帧检测缓存和v4校准，再独立重跑跟踪。PV原始框与初始SHA清单逐项一致；nuScenes来源为此前封存的双模型32线单帧结果。单帧阶段新备份见inputs/COMPLETE.json。复用缓存避免重复GPU推理，不把上次优化后的跟踪框作为检测输入。nuScenes原生没有独立van类，沿用已保存的SAM3自动van分类证据；3D几何来自LiDAR，当前相机不参与3D轨迹关联或异常帧决策。

动态yaw：在固定3D地图中按0.5秒窗口平滑朝向轴，再在速度>=1m/s且轨迹切向与朝向轴差<=40度时轻度融合RTS速度方向（权重0.35、切向项最多15度、总修正最多25度）。低速、横向移动不强行朝向速度方向。world-Z朝向修正保留world roll/pitch；随后完整SE3转换回本帧LiDAR。点云支持检查发生在平滑后的框上。{len(ys)}条轨迹应用；每轨观测角速度P95的中位数从{validation['median_track_p95_before_deg_s']:.2f}降到{validation['median_track_p95_after_deg_s']:.2f}度/秒。这是稳定性统计，没有人工朝向真值，也不推断车头/车尾。

逐框detection保存原模型、model_id、原始score/class/geometry、原始文件和预测ID；tracking保存origin、检测或补框、branch、参考观测、点云支持、尺寸优化及yaw修正。填充框仍能追溯到模型观测。reference_observations.prediction_id是本流水线的中间预测ID，可通过prediction_index.jsonl查到原始模型预测ID和文件，也能直接在对应branch/detections逐帧文件中查询。

独立分支ID为P3-、N3C-、N3M-。合并时如果bus/van覆盖car、motorcycle覆盖bicycle的较小框体积>=60%，按照配置优先保留专用分支，记录双方轨迹、分数、类别和交叠比例；本次{len(report['cross_branch_conflicts'])}项冲突记录，不比较不同模型分数是否已校准。完整的两路结果不删除。这是待审核策略，专用模型的持续误检也可能压制真实car/bicycle，冲突应优先人工复查。

相机功能：YOLO26L检测、YOLO26L-seg像素分割、SAM3七类text+instance/semantic segmentation均做了真实推理。SAM3类别为car/person/bicycle/bus/van/motorcycle/truck；初始8个路段抽检帧，并补充motorcycle正检帧348/516/564。SAM3各类输出实例总数：{json.dumps(coverage)}。每实例保留无损二进制掩膜和显示多边形，另存原图1936×1216索引标签PNG，语义重叠按实例分数处理。检测矩形不会冒充像素分割。YOLO分割没有原生van类，van由SAM3开放文本提供。

实际API已分别测试YOLO检测/分割、SAM3七类分割的任务创建、保存和查看器资产；不同模型、分数阈值和文本配置分别判定缓存，YOLO分割完成不会使SAM3被误跳过。相机任务运行前后3D框SHA一致。当前相机仅验证能力，未应用新的相机跟踪约束或自动异常判定。

使用：在RadarAnnotationToolkit执行 `python scripts/radelft_hybrid_pipeline.py --config configs/pipelines/radelft_scene6_hybrid_v3.json --publish`，再执行 `python scripts/test_radelft_camera_models.py` 和 `python scripts/review_radelft_hybrid_pipeline.py`。当前完成的配置直接复用；改变模型、阈值、算法或数据应更换run_id。配置、输入指纹、备份、来源索引、分支报告、合并冲突和完整导出均在本目录。

所有结果为自动待审核候选，仍有车型误判、偏大的框、持续假目标和不完整遮挡处理。里程计是保留z/roll/pitch的Scene6_lidar_map_v1局部地图，存在累计漂移，不是地理真值。全2793帧视频保留失败帧；别把内部SE3往返误差当作检测或跟踪精度。
'''
    (p.run/'README.zh-CN.md').write_text(body,encoding='utf-8')
    table=''.join(f'<tr><td>{s["track_id"]}</td><td>{s["class_name"]}</td><td>{s["motion_state"]}</td><td>{s["first_observed_frame"]}–{s["last_observed_frame"]}</td><td>{s["supported_observations"]}</td><td>{s["output_boxes"]}</td></tr>' for s in report['tracks'])
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>RaDelft 双路标注流水线 v3</title><style>body{{max-width:1700px;margin:auto;padding:28px;background:#0a1420;color:#deebf4;font:16px/1.8 system-ui}}a{{color:#75dfbd}}img,video{{width:100%}}pre{{white-space:pre-wrap}}table{{width:100%;border-collapse:collapse}}td,th{{padding:7px;text-align:left;border-bottom:1px solid #30445c}}input{{padding:10px;font:inherit}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}</style><h1>RaDelft · 双路LiDAR标注流水线 v3</h1><p>2793帧 · {len(report['tracks'])}条轨迹 · {sum(classes.values())}个框 · 自动待审核</p><p>{html.escape(json.dumps(report['track_counts']))}</p><p><a href="http://localhost:3300/">实际Toolkit</a> · <a href="README.zh-CN.md">方法与复现</a> · <a href="tracks_3dbbx_trackid_provenance.jsonl">全部框+ID+来源</a> · <a href="prediction_index.jsonl">原始预测来源索引</a> · <a href="report.json">分支报告与冲突记录</a> · <a href="review/validation.json">全帧验证</a></p><h2>全部2793帧：合并框 / 相机与LiDAR</h2><video controls preload="metadata" poster="review/merged_000662.jpg" src="review/all_2793_merged_camera_lidar.mp4"></video><p>P3=PV-RCNN；N3C,N3M=nuScenes32。虚线/*为tracking补框，来源与真实检测分数分开保存。</p><h2>两路独立跟踪与合并 · 连续200帧</h2><video controls preload="metadata" src="review/branches_0580_0779.mp4"></video><input id="slider" type="range" min="580" max="779" value="662"><span id="frame-label">662（Toolbox 663）</span><img id="frame" src="review/frames/000662.jpg"><h2>动态框yaw平滑片段</h2><video controls preload="metadata" src="review/dynamic_yaw_review.mp4"></video><p>{len(ys)}条轨迹应用：每轨P95角速度中位数 {validation['median_track_p95_before_deg_s']:.1f} → {validation['median_track_p95_after_deg_s']:.1f}°/s，保留三维倾斜。</p><h2>相机功能测试</h2><p>YOLO检测/真实像素分割、SAM3七类text/实例及语义分割；相机尚未加入3D关联或异常判断。<a href="camera_tests/COMPLETE.json">推理与掩膜校验</a> · <a href="camera_tests/api_integration.json">真实API保存及3D不变检查</a></p><div class="grid"><div><p>YOLO 2D detection</p><img src="camera_tests/yolo26l_2d_detection/000662_overlay.jpg"></div><div><p>YOLO pixel segmentation</p><img src="camera_tests/yolo26l_2d_segmentation/000662_overlay.jpg"></div><div><p>SAM3 seven-class text + pixel masks</p><img src="camera_tests/sam3_text_7_segmentation/000662_overlay.jpg"></div><div><p>SAM3 pedestrians / bicycles</p><img src="camera_tests/sam3_text_7_segmentation/002200_overlay.jpg"></div></div><h2>逐轨汇总</h2><input id="search" placeholder="筛选track ID / 类别 / 动静态"><table><thead><tr><th>ID</th><th>类别</th><th>运动</th><th>观测帧</th><th>真实观测</th><th>输出框</th></tr></thead><tbody>{table}</tbody></table><h2>方法、来源与限制</h2><pre>{html.escape(body)}</pre><script>document.querySelector('#slider').oninput=e=>{{let i=Number(e.target.value);document.querySelector('#frame').src='review/frames/'+String(i).padStart(6,'0')+'.jpg';document.querySelector('#frame-label').textContent=i+'（Toolbox '+(i+1)+'）';}};document.querySelector('#search').oninput=e=>document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase()));</script></html>'''
    (p.run/'index.html').write_text(page,encoding='utf-8');save(out/'COMPLETE.json',dict(status='complete',full_frames=p.n,branch_frames=200,dynamic_frames=interval[1]-interval[0]+1,validation=validation,camera_positive_coverage=coverage));print(json.dumps(validation),flush=True)

if __name__=='__main__':main()
