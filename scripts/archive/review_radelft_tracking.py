"""Validate every live tracked box and render an unfiltered full-scene review."""
from pathlib import Path
import json,sys,csv,hashlib,subprocess,math,os
from collections import Counter,defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'services/api'));sys.path.insert(0,str(ROOT/'services/workers/base'))
from app.adapters.radelft_alignment import RaDelftAlignment,timestamp_ns
from radelft_v4_demo import request,corners,EDGES
from radelft_v4_sequence import clip_segment
from tracking.offline import rotation,xyz

TARGET=Path('D:/Datasets/RaDelft/annotation_v1');SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a';BASE=TARGET/'annotations'/SID
OUT=ROOT/'reports/radelft_scene6_v4/tracking_v1'
COLORS=['#35d07f','#3a7bd5','#ff8c42','#f4d35e','#ff5d8f','#8f7cff','#2ec4b6','#f07167']


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def color(uid):
    h=0
    for c in str(uid).lower():h=((h*31+ord(c)+2**31)%2**32)-2**31
    return COLORS[abs(h)%len(COLORS)]


def draw_boxes(raw,boxes,T,K,font,tracked=False):
    image=raw.copy();draw=ImageDraw.Draw(image);visible=0
    for n,box in enumerate(boxes):
        cp=corners(box)@T[:3,:3].T+T[:3,3];proj=cp@K.T;valid=cp[:,2]>.1
        uv=np.full((8,2),np.nan);uv[valid]=proj[valid,:2]/proj[valid,2,None]
        segments=[clip_segment(uv[a],uv[b],image.width,image.height) for a,b in EDGES if valid[a] and valid[b]];segments=[s for s in segments if s]
        if not segments:continue
        visible+=1;paint=color(box['track_id']) if tracked else '#35d07f' if box['score']>=.7 else '#ffb52d';generated=box.get('source_stage') in ['predicted','interpolated']
        for a,b in segments:
            if generated:
                a,b=np.array(a),np.array(b);length=np.linalg.norm(b-a)
                for t in np.arange(0,max(1,length),15):
                    q0=a+(b-a)*t/max(length,1);q1=a+(b-a)*min(t+9,length)/max(length,1);draw.line([tuple(q0),tuple(q1)],fill=paint,width=4)
            else:draw.line([a,b],fill=paint,width=4)
        points=uv[valid];x=float(np.clip(np.min(points[:,0]),5,image.width-280));y=float(np.clip(np.min(points[:,1])-28-24*(n%3),8,image.height-55))
        state={'static':'S','dynamic':'D','uncertain':'?'}
        label=f'{box["track_id"]} {state.get(box.get("motion_state"),"?")}{"*" if generated else ""}' if tracked else f'{box["class_name"][0]} {box["score"]:.2f}'
        bounds=draw.textbbox((x,y),label,font=font);draw.rectangle([bounds[0]-3,bounds[1]-3,bounds[2]+3,bounds[3]+3],fill='#08101a');draw.text((x,y),label,font=font,fill=paint)
    return image,visible


def encoder(path,log):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-pix_fmt','rgb24','-s','1936x704','-r','10','-i','-','-an','-c:v','libx264',
        '-crf','20','-preset','fast','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stderr=log)


def main():
    OUT.mkdir(exist_ok=True);(OUT/'review_frames').mkdir(exist_ok=True)
    pointer=load(BASE/'active_layer.json');run=BASE/'tracking_runs'/pointer['run_id'];report=load(run/'report.json')
    job=request('/jobs/'+pointer['run_id']);assert job['status']=='completed';save(OUT/'job_completed.json',job);save(OUT/'tracking_report.json',report)
    pose=np.load(TARGET/'odometry/Scene6/lidar_tracking_v1/poses.npz');poses=pose['T_map_from_lidar'];timestamps=pose['timestamps_ns']
    raw_frames=[];tracked_frames=[];paths=defaultdict(list);raw_scores=[];counts=[];stages=Counter();origins=Counter();sizes={};worst=0.;angle_worst=0.;source_ids={};has_backfill=[]
    initial={r['path']:r for r in load(TARGET/'manifests/initial_sha256.json')['files']}
    for i in range(2793):
        source=BASE/'frames'/f'{i:06d}.json';relative=source.relative_to(TARGET).as_posix();assert hashlib.sha256(source.read_bytes()).hexdigest()==initial[relative]['sha256']
        raw=load(source)['annotations'];out=load(run/'frames'/f'{i:06d}.json')['annotations'];raw_frames.append(raw);tracked_frames.append(out)
        source_ids[i]={r['id']:r for r in raw};ids=set();per=Counter()
        for b in out:
            assert b['track_id'] not in ids;ids.add(b['track_id']);dims=xyz(b['size']);uid=b['track_id']
            assert np.isfinite(np.r_[xyz(b['center']),dims,b['yaw'],b['roll'],b['pitch']]).all() and min(dims)>0
            if b['source_model']!='manual':
                if uid in sizes:np.testing.assert_allclose(dims,sizes[uid],atol=1e-10)
                else:sizes[uid]=dims
            expected=poses[i,:3,:3]@xyz(b['center'])+poses[i,:3,3]
            error=float(np.max(abs(expected-xyz(b['world_center']))));worst=max(worst,error)
            expected_R=poses[i,:3,:3]@rotation(b);observed_R=Rotation.from_quat(b['world_rotation_xyzw']).as_matrix();angle_worst=max(angle_worst,float(np.max(abs(expected_R-observed_R))))
            assert error<1e-6 and np.allclose(expected_R,observed_R,atol=1e-6)
            if b['source_stage']=='detected':
                original=source_ids[i][b['id']];assert original['score']>.5;raw_scores.append(original['score'])
            else:assert b['tracking']['source_detection_score'] is None and b['tracking']['score_is_detection'] is False
            assert b['tracking']['point_support']['points']>=2
            if b['tracking']['origin']=='backfill':has_backfill.append((i,b))
            stages[b['source_stage']]+=1;origins[b['tracking']['origin']]+=1;per[b['tracking']['origin']]+=1;paths[uid].append((i,xyz(b['world_center'])))
        counts.append(dict(frame_index=i,timestamp_ns=int(timestamps[i]),raw_boxes=len(raw),eligible_raw=sum(b['score']>.5 for b in raw),tracked_boxes=len(out),**{k:per[k] for k in ['measurement','gap_fill','backfill','forward_fill']}))
    validation=dict(frames=2793,tracks=len(sizes),boxes=sum(stages.values()),stage_counts=dict(stages),origin_counts=dict(origins),
        raw_annotation_files_unchanged=2793,strict_score_gate=True,minimum_observed_source_score=min(raw_scores),fixed_dimensions_per_track=True,
        duplicate_track_ids_in_frame=0,max_center_roundtrip_error_m=worst,max_rotation_matrix_error=angle_worst,
        point_support_checked_for_every_output_box=True,world_frame='Scene6_lidar_map_v1',absolute_geodetic=False,review_status='automatic_unreviewed')
    save(OUT/'validation.json',validation)
    with (OUT/'frame_counts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(counts[0]));w.writeheader();w.writerows(counts)
    with (OUT/'lidar_tracks.jsonl').open('w') as f:
        for i,boxes in enumerate(tracked_frames):f.write(json.dumps(dict(scene='Scene6',frame_index=i,timestamp_ns=int(timestamps[i]),world_frame=validation['world_frame'],annotations=boxes),allow_nan=False)+'\n')
    # A representative, explicitly marked future-observation recovery example.
    summaries={t['track_id']:t for t in report['tracks']}
    examples=[(i,b) for i,b in has_backfill if b['class_name']=='Vehicle' and summaries[b['track_id']]['supported_observations']>=20 and 10<=summaries[b['track_id']]['first_observed_frame']-i<=40 and i>100]
    example=examples[len(examples)//2] if examples else has_backfill[0]
    example_frames=sorted(set([example[0],summaries[example[1]['track_id']]['first_observed_frame']]))
    save(OUT/'backfill_example.json',dict(frame_k=example[0],first_observation=summaries[example[1]['track_id']]['first_observed_frame'],track_id=example[1]['track_id'],point_support=example[1]['tracking']['point_support']))
    ros=Path('D:/Datasets/RaDelft/Scene6/rosDS');files=sorted((ros/'rslidar_points').glob('*.npy'));cameras=sorted((ros/'ueye_left_image_rect_color').glob('*.jpg'));camera_times=np.array([timestamp_ns(p) for p in cameras],dtype=np.int64)
    alignment=RaDelftAlignment(TARGET/'calibration/Scene6/calibration.json',files,ros)
    titlefont=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',25);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',28)
    full_log=(OUT/'video_full.log').open('w');clip_log=(OUT/'video_review.log').open('w');full=encoder(OUT/'tracking_comparison_all_2793.mp4',full_log);clip=encoder(OUT/'tracking_comparison_0580_0679.mp4',clip_log)
    sample_indices=[0,200,400,610,800,1000,1200,1400,1600,1700,1800,2000,2200,2400,2600,2792]
    try:
        for i in range(2793):
            ci=int(np.argmin(abs(camera_times-int(timestamps[i]))));T=alignment.camera_transform(i,int(camera_times[ci]));image=Image.open(cameras[ci]).convert('RGB')
            left,_=draw_boxes(image,[b for b in raw_frames[i] if b['score']>.5],T,alignment.K,font)
            right,_=draw_boxes(image,tracked_frames[i],T,alignment.K,font,True)
            canvas=Image.new('RGB',(1936,704),'#0b1420');draw=ImageDraw.Draw(canvas)
            draw.text((14,10),'原始检测 score > 0.5',font=titlefont,fill='white');draw.text((982,10),'LiDAR-only tracks · S静态 / D动态 / ?待定 / *补框',font=titlefont,fill='white')
            canvas.paste(left.resize((968,608)),(0,48));canvas.paste(right.resize((968,608)),(968,48));draw.text((14,663),f'LiDAR {i} / 2792  |  raw {counts[i]["eligible_raw"]}  |  tracked {len(tracked_frames[i])}  |  自动待审核，未用相机参与关联',font=titlefont,fill='#b6cadc')
            full.stdin.write(canvas.tobytes())
            if 580<=i<=679:clip.stdin.write(canvas.tobytes());canvas.save(OUT/'review_frames'/f'{i:06d}.jpg',quality=92)
            if i in sample_indices or i in example_frames:canvas.save(OUT/f'comparison_{i:06d}.jpg',quality=94)
            if i==610:right.save(OUT/'camera_tracks_000610.jpg',quality=95)
            if i%250==0:print('Rendered tracking comparison',i,'/2793',flush=True)
        full.stdin.close();clip.stdin.close();assert full.wait()==0;assert clip.wait()==0
    finally:
        for process in [full,clip]:
            if process.poll() is None:process.terminate()
        full_log.close();clip_log.close()
    # Fixed-map trajectories retain full 3D centers; this plot is only their XY view.
    fig,ax=plt.subplots(1,2,figsize=(17,8),layout='constrained');ax[0].plot(poses[:,0,3],poses[:,1,3],c='#4b6077',lw=1,label='ego LiDAR path')
    for t in report['tracks']:
        p=np.array([x[1] for x in paths[t['track_id']]])
        c={'static':'#2188bf','dynamic':'#ef7b30','uncertain':'#979ca3'}[t['motion_state']]
        if t['motion_state']=='static':ax[0].scatter(*p[0,:2],s=9,c=c)
        else:ax[0].plot(p[:,0],p[:,1],c=c,lw=.7,alpha=.65)
    ax[0].axis('equal');ax[0].set(xlabel='Fixed LiDAR map X [m]',ylabel='Map Y [m]',title='Blue: static / Orange: dynamic / Gray: uncertain')
    ax[1].plot([r['eligible_raw'] for r in counts],lw=.6,label='raw detections >0.5');ax[1].plot([r['tracked_boxes'] for r in counts],lw=.6,label='tracked + supported fills');ax[1].legend();ax[1].set(xlabel='LiDAR frame',ylabel='Boxes',title='Every frame retained in the review')
    for a in ax:a.grid(alpha=.2)
    fig.savefig(OUT/'tracking_overview.png',dpi=150);plt.close(fig)
    sheet=Image.new('RGB',(1936,1408),'#0b1420')
    for n,i in enumerate(sample_indices):sheet.paste(Image.open(OUT/f'comparison_{i:06d}.jpg').resize((484,352)),((n%4)*484,(n//4)*352))
    sheet.save(OUT/'contact_sheet.jpg',quality=94)
    tracks=report['tracks'];htmlrows=''.join(f'<tr data-search="{t["track_id"]} {t["class_name"]} {t["motion_state"]}"><td>{t["track_id"]}</td><td>{t["class_name"]}</td><td>{t["motion_state"]}</td><td>{t["first_observed_frame"]}–{t["last_observed_frame"]}</td><td>{t["supported_observations"]}</td><td>{t["output_boxes"]}</td><td>{t["global_speed_mps"]:.2f}</td><td>{" / ".join(f"{x:.2f}" for x in t["fixed_size"].values())}</td></tr>' for t in tracks)
    doc=f'''# Scene6 LiDAR-only tracking v1

当前运行：{pointer['run_id']}。2793帧全部处理，输入严格score>0.5，输出{validation['boxes']}个框、{len(tracks)}条轨迹；运动分类{report['motion_counts']}。所有自动结果待审核。

借鉴CamLabel3D tracking.py的同类Hungarian分配、运动预测和离线tracklet连接，以及trajectory_compare.py的前向/后向轨迹平滑；移植为LiDAR XYZ和完整SE3地图位姿，未使用图像2D代价、camera检测或radar。此前在线Kalman tracking已替换。

位姿使用v4逐点补偿后的扫描每0.5秒重新配准，共559组、556组通过质量门限；3组回退原运动先验并标记18帧复核。中间帧按SE3分配端点修正。世界坐标是固定的Scene6_lidar_map_v1，原点/轴取首帧LiDAR，不是已验证的UTM/ENU地理坐标；保留高度、roll和pitch，没有平路约束，也没有套用未验证的GNSS设备到LiDAR外参。轨迹仍可能累计漂移。

流程：同类一对一地图关联→断轨连接→至少3个真实观测确认，短而弱的轨迹还必须有强点云几何支持→类别尺寸范围及轨迹MAD异常检查→每条track固定稳健尺寸→静态位置/姿态稳健汇总或动态XYZ RTS平滑→帧间补全、未来观测回填和短时延伸→逐帧LiDAR回波支持检查→重复几何抑制。

静态目标最多向前回填50帧、向后延伸20帧，动态目标最多各10帧，最大距离60m；实际回填取决于该帧是否有足够点云支持。没有证据的遮挡段不会强行填满。未检出过的目标不能凭跟踪自动创造。长间隔、邻近同类目标、误检持久目标和尺寸偏差仍需人工审核。

短轨迹若地图位置集中但运动尚不明确，会尝试最多20帧的静态位置假设回填，仍逐帧检验回波数量、立体表面覆盖和距离。它们保留uncertain分类及static_anchor_hypothesis_motion_unresolved标记，world_velocity为null，不把零速度假设当成已确认静态；没有足够几何支持的短轨迹不进入结果。

observed/detected的score为原检测分数；补框score是该轨迹真实观测的中位分数，不是补框上的新检测概率。tracking.source_detection_score对补框为null，score_is_detection=false。tracking.origin区分measurement/gap_fill/backfill/forward_fill；source_stage区分detected/interpolated/predicted。输入门限不等于补框置信度。车辆朝向按π等价轴稳定，前后朝向仍需复核。

每个框保存本帧native LiDAR的XYZ、roll/pitch/yaw、固定长宽高、track_id、地图坐标world_center、完整world_rotation_xyzw、world_velocity、motion_state与点云支持数。输出世界坐标和本地框做了逐框SE3往返核对，最大中心误差{worst:.3g}m，最大旋转矩阵差{angle_worst:.3g}；这是实现一致性，不是跟踪真值精度。

原始检测仍在annotations/{SID}/frames且2793文件SHA不变；新层在annotations/{SID}/tracking_runs/{pointer['run_id']}/frames，active_layer.json原子指向完成的新层。取消或中断在暂存层，不激活半套结果；人工编辑保存到当前层并锁定，重跑保留人工框。Show→3D annotation layer可切换当前跟踪与原始检测。相机标签S/D/?表示运动类别，星号及虚线表示补框。

拒绝原因与轨迹汇总见tracking_report.json；原始候选保留，不能把未确认候选等同测量真值的误检。完整279.3秒视频包含全部帧，原图没有裁剪隐藏偏差；100帧短片和滑块用于逐帧检查。
'''
    (OUT/'README.zh-CN.md').write_text(doc,encoding='utf-8')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Scene6 LiDAR-only Tracking</title><style>body{{max-width:1600px;margin:auto;padding:26px;background:#0b1420;color:#dce8f4;font:16px/1.8 system-ui,"Microsoft YaHei"}}a{{color:#80dbee}}video,img{{width:100%}}.card{{background:#172539;border-radius:12px;padding:20px;margin:20px 0}}table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:7px;border-bottom:1px solid #354b64;text-align:left}}input{{font:inherit;padding:8px;width:55%}}.scroll{{max-height:650px;overflow:auto}}</style>
<h1>Scene6 · LiDAR-only 离线标注跟踪</h1><div class="card"><b>2793帧 · {len(tracks)}条轨迹 · {validation['boxes']}个输出框</b><p>真实检测输入score&gt;0.5。{report['motion_counts']}。原始2793个检测文件保留，新跟踪结果为独立可编辑层。所有自动结果仍待审核。</p><p><a href="http://localhost:3400/">实际Toolbox</a> · <a href="README.zh-CN.md">完整方法和限制</a> · <a href="validation.json">全帧验证</a> · <a href="lidar_tracks.jsonl">3D框+track ID+地图坐标导出</a> · <a href="frame_counts.csv">逐帧计数</a> · <a href="tracking_report.json">轨迹和拒绝原因</a></p></div>
<h2>全部2793帧：原始检测 / 跟踪结果</h2><video controls preload="metadata" poster="comparison_000610.jpg" src="tracking_comparison_all_2793.mp4"></video><p>全长279.3秒，10fps。左侧原始检测score&gt;0.5；右侧使用稳定ID颜色。S静态、D动态、?待定；星号和虚线是补框。该视频保留全部结果，未按类别或表现选择帧。</p>
<h2>580–679连续100帧</h2><video controls preload="metadata" src="tracking_comparison_0580_0679.mp4"></video><p id="frame-label">610</p><input id="slider" type="range" min="580" max="679" value="610"><img id="frame" src="review_frames/000610.jpg">
<h2>未来观测回填示例</h2><p>track {example[1]['track_id']}，首次真实检测在{summaries[example[1]['track_id']]['first_observed_frame']}帧，已在第{example[0]}帧根据地图位置和该帧{example[1]['tracking']['point_support']['points']}个LiDAR回波支持回填。补框来源明确保留，不冒充该帧有检测。</p><img src="comparison_{example[0]:06d}.jpg"><p><a href="backfill_example.json">该示例参数</a></p>
<img src="tracking_overview.png"><img src="contact_sheet.jpg"><h2>轨迹表</h2><input id="search" placeholder="筛选ID、类别、static/dynamic/uncertain"><div class="scroll"><table id="tracks"><thead><tr><th>ID</th><th>类别</th><th>运动</th><th>真实观测范围</th><th>有点支持观测</th><th>输出框</th><th>地图速度m/s</th><th>固定长/宽/高m</th></tr></thead><tbody>{htmlrows}</tbody></table></div>
<div class="card"><p>地图为完整三维LiDAR里程计的固定局部参考系，保留高度和俯仰，不是已测量的地理真值。静态/动态分类仍受检测和里程计误差影响；持续误检可能存活，短暂真实目标也可能未通过确认，需要人工审核。未使用camera/radar参与跟踪。</p></div>
<script>document.getElementById('slider').oninput=e=>{{let i=Number(e.target.value);document.getElementById('frame').src='review_frames/'+String(i).padStart(6,'0')+'.jpg';document.getElementById('frame-label').textContent='LiDAR frame '+i;}};document.getElementById('search').oninput=e=>{{let q=e.target.value.toLowerCase();document.querySelectorAll('#tracks tbody tr').forEach(r=>r.hidden=!r.dataset.search.toLowerCase().includes(q));}};</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8');print(json.dumps(validation),flush=True)


if __name__=='__main__':main()
