"""Validate all v2 boxes and render every frame: camera comparison + LiDAR BEV."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,csv,hashlib,html,json,subprocess,time
from collections import Counter,defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
from radelft_annotation_v2_raw import ROOT,DATA,RUN,SID,save
from radelft_annotation_v2_track import TRACK,OUT,RUN_ID,TARGETS,sha
from radelft_annotation_v2_fuse import xyz,rotation,SIGNS
from radelft_v4_sequence import clip_segment

EDGES=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
COLORS={'bus':'#ff9d54','truck':'#78abff','van':'#50edaf','motorcycle':'#d6a2ff','car':'#c8d5e5','pedestrian':'#ff86a8','bicycle':'#f9df7b'}
FONT=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',25)
SMALL=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
CN=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)

def corners(b):return (SIGNS*xyz(b['size']))@rotation(b).T+xyz(b['center'])

def camera_overlay(image,rows,cal,tracked=False):
    image=image.copy();draw=ImageDraw.Draw(image);T=np.array(cal['camera_rgb_lidar_to_camera']);K=np.array(cal['camera_rgb_intrinsics']['K'])
    for b in rows:
        cp=corners(b)@T[:3,:3].T+T[:3,3];q=cp@K.T;valid=cp[:,2]>.1;uv=np.full((8,2),np.nan);uv[valid]=q[valid,:2]/q[valid,2,None]
        segments=[clip_segment(uv[a],uv[c],image.width,image.height) for a,c in EDGES if valid[a] and valid[c]];segments=[s for s in segments if s]
        if not segments:continue
        color=COLORS[b['class_name']];generated=b.get('source_stage') in ('predicted','interpolated')
        for a,c in segments:
            if generated:
                a=np.array(a);c=np.array(c);length=np.linalg.norm(c-a)
                for t in np.arange(0,max(1,length),16):draw.line([tuple(a+(c-a)*t/max(1,length)),tuple(a+(c-a)*min(t+9,length)/max(1,length))],fill=color,width=4)
            else:draw.line([a,c],fill=color,width=4)
        label=f'{b["class_name"]} {b["track_id"]}'+(' *' if generated else '') if tracked else f'{b["class_name"]} {b["score"]:.2f}'
        x=float(np.clip(np.nanmin(uv[:,0]),4,image.width-350));y=float(np.clip(np.nanmin(uv[:,1])-30,4,image.height-45))
        bounds=draw.textbbox((x,y),label,font=FONT);draw.rectangle(bounds,fill='#07121f');draw.text((x,y),label,font=FONT,fill=color)
    return image

def bev(points,rows,title):
    w,h=968,420;xmin,xmax=-15,70
    ymax=(w-1)/(h-1)*(xmax-xmin)/2;ymin=-ymax  # equal pixels/metre in both axes
    def px(p):return np.column_stack([(ymax-p[:,1])/(ymax-ymin)*(w-1),(xmax-p[:,0])/(xmax-xmin)*(h-1)])
    p=px(points[:,:3]);valid=(p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)&(points[:,2]>-3)&(points[:,2]<5)
    p=p[valid].astype(int);arr=np.zeros((h,w,3),dtype=np.uint8)+np.array([9,17,28],dtype=np.uint8);arr[p[:,1],p[:,0]]=[87,107,125]
    image=Image.fromarray(arr);draw=ImageDraw.Draw(image)
    for b in rows:
        xy=px(corners(b)[[0,1,2,3,0]]);color=COLORS[b['class_name']]
        draw.line([tuple(q) for q in xy],fill=color,width=3)
        p0=px(np.array([xyz(b['center'])]))[0]
        if 0<p0[0]<w-150 and 20<p0[1]<h-25:draw.text(tuple(p0),b.get('track_id') or b['class_name'],font=SMALL,fill=color,stroke_width=1,stroke_fill='#07121f')
    origin=px(np.zeros((1,3)))[0];draw.ellipse([origin[0]-5,origin[1]-5,origin[0]+5,origin[1]+5],fill='white')
    draw.rectangle([0,0,w,30],fill='#07121f');draw.text((10,3),title,font=SMALL,fill='white');return image

def encoder(path,log):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-pix_fmt','rgb24','-s','1936x1140','-r','10','-i','-',
        '-an','-c:v','libx264','-crf','21','-preset','fast','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stderr=log)

def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    while not (TRACK/'run.json').is_file() or json.loads((TRACK/'run.json').read_text()).get('status')!='complete':
        if not args.watch:raise ValueError('Tracking incomplete')
        time.sleep(5)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'frames').mkdir(exist_ok=True)
    report=json.loads((TRACK/'report.json').read_text());pose=np.load(DATA/'odometry/Scene6/lidar_tracking_v1/poses.npz');poses=pose['T_map_from_lidar']
    timeline=json.loads((RUN/'timeline.json').read_text())['frames'];cache={p.name:p for p in (DATA/'cache/radelft/Scene6/points').glob('*/*.npy')}
    singles=[];tracked=[];sizes={};stages=Counter();classes=Counter();worst=0;angle=0;frame_counts=[];trackframes=defaultdict(list)
    export=(OUT/'tracks_3dbbx_trackid.jsonl').open('w',encoding='utf-8')
    for i in range(2793):
        raw=json.loads((RUN/'frames'/f'{i:06d}.json').read_text())['annotations'];rows=json.loads((TRACK/'frames'/f'{i:06d}.json').read_text())['annotations']
        singles.append(raw);tracked.append(rows);ids=set();sources={b['id']:b for b in raw}
        for b in rows:
            uid=b['track_id'];assert uid not in ids;ids.add(uid);assert b['class_name'] in TARGETS
            d=xyz(b['size']);assert np.isfinite(np.r_[d,xyz(b['center']),b['roll'],b['pitch'],b['yaw']]).all()
            if uid in sizes:np.testing.assert_allclose(d,sizes[uid],atol=1e-10)
            else:sizes[uid]=d
            expected=poses[i,:3,:3]@xyz(b['center'])+poses[i,:3,3];worst=max(worst,float(np.max(abs(expected-xyz(b['world_center'])))))
            expectedR=poses[i,:3,:3]@rotation(b);angle=max(angle,float(np.max(abs(expectedR-Rotation.from_quat(b['world_rotation_xyzw']).as_matrix()))))
            assert worst<1e-6 and angle<1e-6
            if b['source_stage']=='detected':assert sources[b['id']]['score']>.5
            else:assert b['tracking']['source_detection_score'] is None and not b['tracking']['score_is_detection']
            assert b['tracking']['point_support']['points']>=2
            classes[b['class_name']]+=1;stages[b['source_stage']]+=1;trackframes[uid].append(i)
        frame_counts.append(dict(frame_index=i,singleframe_boxes=len(raw),tracked_boxes=len(rows),**dict(Counter(b['class_name'] for b in rows))))
        export.write(json.dumps(dict(frame_index=i,timestamp_ns=int(pose['timestamps_ns'][i]),world_frame='Scene6_lidar_map_v1',annotations=rows),allow_nan=False)+'\n')
    export.close()
    for item in json.loads((TRACK/'protected_inputs_sha256.json').read_text())['files']:assert sha(DATA/item['path'])==item['sha256']
    for item in json.loads((RUN/'singleframe_sha256.json').read_text())['files']:assert sha(RUN/item['path'])==item['sha256']
    validation=dict(frames=2793,class_counts=classes,track_counts=report['track_counts'],tracks=len(sizes),stage_counts=stages,
        max_center_roundtrip_error_m=worst,max_rotation_matrix_error=angle,fixed_dimensions=True,strict_source_score_above=.5,
        immutable_singleframe_hashes_verified=True,original_labels_calibration_unchanged=True,review_status='automatic_unreviewed',
        accuracy_against_ground_truth='not_available',geometry_association='lidar_only',camera_use='van semantic subclass only')
    save(OUT/'validation.json',validation)
    with (OUT/'frame_counts.csv').open('w',newline='') as f:
        keys=['frame_index','singleframe_boxes','tracked_boxes',*TARGETS];w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(frame_counts)
    van_target=[b for b in tracked[662] if b['class_name']=='van' and 15<b['center']['x']<25 and -6<b['center']['y']<0]
    save(OUT/'target_van_frame662.json',dict(frame_index=662,toolbox_display_frame=663,annotations=van_target))
    motors=[i for i,rows in enumerate(tracked) if any(b['class_name']=='motorcycle' and 5<b['center']['x']<30 and abs(b['center']['y'])<8 for b in rows)]
    motor_center=motors[len(motors)//2] if motors else 1300;motor_range=(max(0,motor_center-50),min(2792,motor_center+49))
    sample=sorted(set([0,200,400,580,620,640,660,662,663,670,680,700,780,1000,1400,1800,2200,2600,2792,motor_center]))
    logs=[(OUT/f'{name}.log').open('w') for name in ['all_frames','van_bus','motorcycle']]
    processes=[encoder(OUT/name,log) for name,log in zip(['all_2793_camera_lidar.mp4','van_bus_0580_0779.mp4','motorcycle_review.mp4'],logs)]
    try:
        for i in range(2793):
            cal=json.loads((RUN/'calibration'/f'{i:06d}.json').read_text());path=Path(timeline[i]['camera']['rgb']['path'].replace('/workspace-data/radelft','D:/Datasets/RaDelft'))
            image=Image.open(path).convert('RGB');left=camera_overlay(image,singles[i],cal);right=camera_overlay(image,tracked[i],cal,True)
            points=np.load(cache[Path(timeline[i]['lidar_path']).name])
            canvas=Image.new('RGB',(1936,1140),'#07121f');draw=ImageDraw.Draw(canvas)
            draw.text((12,9),'单帧七类检测 score > 0.5',font=CN,fill='white');draw.text((980,9),'四类离线跟踪 · ID固定 · 虚线/*表示补框',font=CN,fill='white')
            canvas.paste(left.resize((968,608)),(0,46));canvas.paste(right.resize((968,608)),(968,46))
            canvas.paste(bev(points,singles[i],'LiDAR BEV / single frame / equal metric axes'),(0,654))
            canvas.paste(bev(points,tracked[i],'LiDAR BEV / tracked bus, truck, van, motorcycle'),(968,654))
            draw.text((12,1086),f'LiDAR frame {i} / 2792 | Toolbox {i+1} | single {len(singles[i])} | tracks {len(tracked[i])} | 自动结果待审核',font=CN,fill='white')
            processes[0].stdin.write(canvas.tobytes())
            if 580<=i<=779:processes[1].stdin.write(canvas.tobytes());canvas.save(OUT/'frames'/f'{i:06d}.jpg',quality=88)
            if motor_range[0]<=i<=motor_range[1]:processes[2].stdin.write(canvas.tobytes())
            if i in sample:canvas.save(OUT/f'frame_{i:06d}.jpg',quality=95)
            if i==662:right.save(OUT/'van_camera_000662.jpg',quality=96)
            if i%250==0:print('Rendered',i,'/2793',flush=True)
        for process in processes:process.stdin.close()
        for process in processes:assert process.wait()==0
    finally:
        for process in processes:
            if process.poll() is None:process.terminate()
        for log in logs:log.close()
    with (OUT/'tracks.csv').open('w',newline='') as f:
        fields=['track_id','class_name','motion_state','first_observed_frame','last_observed_frame','supported_observations','output_boxes','global_speed_mps']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(report['tracks'])
    sheet=Image.new('RGB',(1936,1140),'#07121f')
    for n,i in enumerate([580,620,640,662,670,680,700,780]):sheet.paste(Image.open(OUT/f'frame_{i:06d}.jpg').resize((484,570)),((n%4)*484,(n//4)*570))
    sheet.save(OUT/'contact_sheet.jpg',quality=94)
    sealed=json.loads((RUN/'SEALED.json').read_text());count=sealed['class_counts']
    readme=f'''# Scene6 七类检测与四类跟踪 v2

已处理全部2793帧。单帧检测计数：{json.dumps(count,ensure_ascii=False)}。四类跟踪计数：{json.dumps(report['track_counts'],ensure_ascii=False)}；总框{sum(classes.values())}，其中{json.dumps(stages,ensure_ascii=False)}。自动待审核。

双模型为 CenterPoint DynamicPillar nuScenes + VoxelNeXt nuScenes，单帧32条原生通道，保留原强度；六种原生类别 car/truck/bus/pedestrian/bicycle/motorcycle，严格 score>0.5。每框验证当前完整点云回波；按同族3D IoU抑制重复，所有原始输出和备选分类均保存。

nuScenes 权重没有独立 van 类。SAM3 用完整图像文本 van 自动检索，无人工2D提示；匹配 LiDAR 框投影，图像分数>=0.65、IoU>=0.5且满足厢式车尺寸范围才标记 van 候选。3D中心、尺寸、方向没有根据图像修改。detection.raw_class、alternatives、van_evidence 保存完整来源，车型仍需审核。相机不提供深度、不参与3D几何拟合和轨迹关联。

跟踪沿用 CamLabel3D-derived 离线算法和原6DoF里程计 Scene6_lidar_map_v1，保留z、roll、pitch；商业车共用 Vehicle 关联，避免 car/truck/bus/van 标签抖动断轨，自行车可为 motorcycle 轨迹提供关联过渡。最终仅发布有足够 bus/truck/van/motorcycle 观测证据的轨迹。van 至少2帧自动图像证据且加权占比>=15%；bus/truck 至少3帧同类证据、至少5次真实观测且占比>=20%；motorcycle 至少3帧且占比>=20%。car-only 与 bicycle-only 轨迹不发布。真实观测优先于3D IoU>0.3的重叠商业车补框，拒绝记录保存在报告。

每条轨迹固定稳健尺寸，剔除尺寸异常观测；地图一对一关联、离线断轨连接、静态稳健位置或动态XYZ RTS平滑。静态最多回填50帧/延伸20帧，动态最多各10帧，范围65米。真实观测、gap_fill、backfill、forward_fill 明确区分，所有输出均检查当前点云支持；补框分数为观测分数中位数，source_detection_score=null，不等于该帧重新检出。

独立备份：{sealed['backup']}，SHA256 {sealed['backup_sha256']}。包含两模型2793帧原始输出、van图像证据、七类单帧标注、逐帧有效相机变换和配置。创建后逐项校验压缩包CRC与SHA，再开始tracking。单帧标注和旧PV-RCNN文件保持不变；新跟踪层 {RUN_ID}。Show菜单可选当前结果、新七类检测、原PV检测及旧跟踪；比较层只读。复现 scripts/radelft_annotation_v2_raw.py、radelft_van_semantic.py、radelft_annotation_v2_fuse.py、radelft_annotation_v2_track.py。

所有2793帧视频不筛掉失败帧。左侧七类单帧检测，右侧四类轨迹，上方相机、下方LiDAR鸟瞰；虚线和星号为补框。580–779帧短片覆盖目标白色厢式货车和公交车；motorcycle_review.mp4范围 {motor_range}。帧号从0开始，Toolbox显示+1。目标帧662的右侧van轨迹为 {[b['track_id'] for b in van_target]}。

validation.json 核对每框世界/局部SE3往返、同轨尺寸、唯一ID、来源分数及点云支持；最大中心实现误差{worst:.3g}米。没有人工真值，不能将实现一致性当作检测/跟踪准确率。里程计保留上一版的质量与漂移限制；持续误检、遮挡下类别混淆、相邻车辆误关联及框偏大需要人工审核，未强行保证全部目标检出。
'''
    (OUT/'README.zh-CN.md').write_text(readme,encoding='utf-8')
    rows=''.join(f'<tr><td>{html.escape(t["track_id"])}</td><td>{t["class_name"]}</td><td>{t["motion_state"]}</td><td>{t["first_observed_frame"]}–{t["last_observed_frame"]}</td><td>{t["supported_observations"]}</td><td>{t["output_boxes"]}</td></tr>' for t in report['tracks'])
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Scene6 七类检测 / 四类跟踪 v2</title><style>body{{max-width:1680px;margin:auto;padding:28px;background:#09131f;color:#deebf4;font:16px/1.8 system-ui}}a{{color:#7ce5c1}}video,img{{width:100%}}table{{width:100%;border-collapse:collapse}}td,th{{padding:7px;border-bottom:1px solid #30465b;text-align:left}}pre{{white-space:pre-wrap}}input{{padding:10px;font:inherit}}</style><h1>Scene6 · van 已独立标记 · 七类检测 / 四类跟踪</h1><p>2793帧 · {sum(count.values())}个单帧框 · {len(sizes)}条轨迹 · {sum(classes.values())}个跟踪框。自动结果待审核。</p><p>单帧：{html.escape(json.dumps(count))}<br>跟踪：{html.escape(json.dumps(report['track_counts']))}</p><p><a href="http://localhost:3400/">实际 Toolkit</a> · <a href="README.zh-CN.md">方法和限制</a> · <a href="validation.json">全帧校验</a> · <a href="tracks.csv">轨迹表</a> · <a href="tracks_3dbbx_trackid.jsonl">3D框与track ID</a> · <a href="../../../{sealed['backup']}">单帧独立备份</a></p><h2>白色厢式货车及公交车 · 连续200帧</h2><video controls preload="metadata" poster="frame_000662.jpg" src="van_bus_0580_0779.mp4"></video><p>左：七类单帧；右：四类跟踪。上：camera；下：LiDAR BEV。虚线/*为补框，图像仅提供van类别证据。</p><input id="slider" type="range" min="580" max="779" value="662"><span id="number">662（Toolbox 663）</span><img id="frame" src="frames/000662.jpg"><h2>摩托车连续帧</h2><video controls preload="metadata" src="motorcycle_review.mp4"></video><h2>全部2793帧，不筛掉失败帧</h2><video controls preload="metadata" src="all_2793_camera_lidar.mp4"></video><img src="contact_sheet.jpg"><h2>轨迹</h2><input id="search" placeholder="筛选 ID / van / bus / truck / motorcycle"><table><thead><tr><th>ID</th><th>类别</th><th>运动</th><th>观测帧</th><th>真实观测</th><th>输出框</th></tr></thead><tbody>{rows}</tbody></table><h2>方法与限制</h2><pre>{html.escape(readme)}</pre><script>document.querySelector('#slider').oninput=e=>{{let i=Number(e.target.value);document.querySelector('#frame').src='frames/'+String(i).padStart(6,'0')+'.jpg';document.querySelector('#number').textContent=i+'（Toolbox '+(i+1)+'）';}};document.querySelector('#search').oninput=e=>document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase()));</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8');save(OUT/'COMPLETE.json',dict(validation=validation,video_frames=2793,video_fps=10,van_target_track_ids=[b['track_id'] for b in van_target],motor_range=motor_range))
    print(json.dumps(validation),flush=True)

if __name__=='__main__':main()
