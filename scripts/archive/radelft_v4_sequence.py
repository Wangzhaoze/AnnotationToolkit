"""Render consecutive Toolbox detections, preserving frame order and untracked jitter."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from radelft_v4_demo import ROOT, EDGES, corners, request

sys.path.insert(0, str(ROOT/'services/api'))
from app.adapters.radelft_alignment import RaDelftAlignment, timestamp_ns


def clip_segment(a, b, width, height):
    """Clip a projected segment to the canvas without changing its geometry."""
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);delta=b-a;lo,hi=0.,1.
    for p,q in [(-delta[0],a[0]),(delta[0],width-1-a[0]),(-delta[1],a[1]),(delta[1],height-1-a[1])]:
        if abs(p)<1e-12:
            if q<0:return None
        elif p<0:lo=max(lo,q/p)
        else:hi=min(hi,q/p)
        if lo>hi:return None
    return tuple(a+lo*delta),tuple(a+hi*delta)


def overlay(image, annotations, transform, projection, font):
    image=image.copy();draw=ImageDraw.Draw(image);records=[];visible=0
    for number,box in enumerate(annotations):
        xyz=corners(box);cp=xyz@transform[:3,:3].T+transform[:3,3]
        q=np.column_stack([cp,np.ones(8)])@projection.T
        with np.errstate(divide='ignore',invalid='ignore'):uv=q[:,:2]/q[:,2:3]
        valid=(cp[:,2]>1e-5)&np.isfinite(uv).all(axis=1);segments=[]
        for a,b in EDGES:
            if not valid[a] or not valid[b]:continue
            clipped=clip_segment(uv[a],uv[b],image.width,image.height)
            if clipped:segments.append(clipped)
        row=dict(**box,corners_lidar_header=xyz.tolist(),corners_camera=cp.tolist(),
            pixels=[p.tolist() if np.isfinite(p).all() else None for p in uv],drawn_edges=len(segments),visible_in_image=bool(segments))
        records.append(row)
        if not segments:continue
        visible+=1;color=(45,245,120) if box['score']>=.7 else (255,185,45)
        for segment in segments:draw.line(segment,fill=color,width=4)
        points=uv[valid];x=float(np.clip(points[:,0].min(),4,image.width-180))
        y=float(np.clip(points[:,1].min()-28-26*(number%3),34,image.height-32))
        category='V' if box['class_name'] in ('Vehicle','Car') else 'P' if box['class_name']=='Pedestrian' else 'B'
        label=f'{category} {box["score"]:.2f}';bounds=draw.textbbox((x,y),label,font=font)
        draw.rectangle((bounds[0]-3,bounds[1]-3,bounds[2]+3,bounds[3]+3),fill=(8,16,24))
        draw.text((x,y),label,font=font,fill=color)
    return image,records,visible


def encoder(path,width,height,fps,log):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','18',
        '-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stderr=log)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--start',type=int,default=580);parser.add_argument('--end',type=int,default=679)
    args=parser.parse_args();out=ROOT/f'reports/radelft_scene6_v4/continuous_{args.start:04d}_{args.end:04d}'
    (out/'frames').mkdir(parents=True,exist_ok=True)
    state=request('/projects/current')['project'];sid=state['current_sequence_id']
    assert state['dataset']['reference']=={'dataset_id':'radelft','scene_id':'Scene6'}
    timeline=request(f'/sequences/{sid}/timeline')['frames'];selected=timeline[args.start:args.end+1]
    assert [r['frame_index'] for r in selected]==list(range(args.start,args.end+1))
    dataset=Path('D:/Datasets/RaDelft');ros=dataset/'Scene6/rosDS';files=sorted((ros/'rslidar_points').glob('*.npy'))
    calfile=ROOT/'services/datasets/radelft/calibration/Scene6/calibration.json';alignment=RaDelftAlignment(calfile,files,ros)
    root=ROOT/Path(state['project']['root_path']).relative_to('/workspace')
    annotations_root=root/'annotations'/sid/'frames'
    initial=json.loads((out/'job_initial.json').read_text(encoding='utf-8-sig'));job=request('/jobs/'+initial['id'])
    assert job['status']=='completed',job
    (out/'job_completed.json').write_text(json.dumps(job,indent=2))
    # Compare the lightweight export path to the actual API on the previously cached example.
    sample=request(f'/sequences/{sid}/frames/610');camera_ns=timestamp_ns(Path(sample['camera']['rgb']['path']))
    np.testing.assert_allclose(alignment.camera_transform(610,camera_ns),sample['calibration']['camera_rgb_lidar_to_camera'],atol=1e-12)
    projection=np.column_stack([alignment.K,np.zeros(3)])
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    title=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',27)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    full_path=out/'camera_boxes_10fps.mp4';review_path=out/'comparison_5fps.mp4';logs=[];processes=[]
    for path,width,height,fps in [(full_path,1936,1280,10),(review_path,1920,1280,5)]:
        log=path.with_suffix('.log').open('w');logs.append(log);processes.append(encoder(path,width,height,fps,log))
    rows=[];roi=(960,640,1936,1216)
    try:
        for row in selected:
            i=row['frame_index'];annotation_path=annotations_root/f'{i:06d}.json';source=annotation_path.read_bytes();saved=json.loads(source)
            assert saved['frame_index']==i and saved.get('meta',{}).get('detection_completed') is True
            annotations=saved['annotations'];assert all(r.get('source_stage')=='detected' for r in annotations)
            camera=row['camera']['rgb'];assert camera['available']
            image_path=dataset/Path(camera['path']).relative_to('/workspace-data/radelft');camera_ns=timestamp_ns(image_path)
            with Image.open(image_path) as opened:raw=opened.convert('RGB')
            transform=alignment.camera_transform(i,camera_ns);image,boxes,visible=overlay(raw,annotations,transform,projection,font)
            image.save(out/'frames'/f'{i:06d}.jpg',quality=94,subsampling=0)
            full=Image.new('RGB',(1936,1280),(11,18,28));full.paste(image,(0,64));d=ImageDraw.Draw(full)
            d.text((16,6),f'LiDAR {i}  |  Camera {camera["index"]}  |  v4  |  10 FPS 原速  |  {len(boxes)} 个框 / {visible} 个入画',font=title,fill='white')
            processes[0].stdin.write(np.asarray(full).tobytes())
            review=Image.new('RGB',(1920,1280),(11,18,28));d=ImageDraw.Draw(review)
            d.text((16,6),f'RGB 原图 / LiDAR {i}',font=title,fill='white')
            d.text((976,6),'PV-RCNN 逐帧 3D 框 / 0.5 倍速',font=title,fill='white')
            review.paste(raw.resize((960,603)),(0,52));review.paste(image.resize((960,603)),(960,52))
            d.text((16,665),'下方：右侧车辆放大；绿 ≥0.7、橙 0.3–0.7；未做跟踪、插帧或平滑，保留误检和漏检',font=small,fill='white')
            review.paste(raw.crop(roi).resize((960,567)),(0,705));review.paste(image.crop(roi).resize((960,567)),(960,705))
            processes[1].stdin.write(np.asarray(review).tobytes())
            if i in (args.start,600,610,620,640,args.end):review.save(out/f'review_{i:04d}.jpg',quality=95)
            rows.append(dict(frame_index=i,camera_index=camera['index'],lidar_timestamp_ns=int(alignment.timestamps[i]),
                camera_timestamp_ns=camera_ns,camera_delta_ns=camera_ns-int(alignment.timestamps[i]),
                detections=len(boxes),visible=visible,annotation_sha256=hashlib.sha256(source).hexdigest(),
                effective_camera_T=transform.tolist(),boxes=boxes))
            if (i-args.start)%20==0:print('rendered',i-args.start+1,'/',len(selected),'frame',i,flush=True)
    finally:
        for process in processes:
            process.stdin.close()
        codes=[p.wait() for p in processes]
        for log in logs:log.close()
    assert codes==[0,0],codes
    header_deltas=np.diff([r['lidar_timestamp_ns'] for r in rows])/1e9
    result=dict(sequence_id=sid,calibration_id=alignment.document['calibration_id'],calibration_sha256=alignment.sha256,
        model='OpenPCDet PV-RCNN KITTI',score_threshold=.3,start_frame=args.start,end_frame=args.end,frame_count=len(rows),
        frames_contiguous=True,frame_interval_s=dict(min=float(header_deltas.min()),median=float(np.median(header_deltas)),max=float(header_deltas.max())),
        full_video=dict(file=full_path.name,fps=10,width=1936,height=1280,frames=len(rows),duration_s=len(rows)/10),
        slow_comparison=dict(file=review_path.name,fps=5,width=1920,height=1280,frames=len(rows),duration_s=len(rows)/5,crop=list(roi)),
        tracking=False,temporal_smoothing=False,interpolation=False,zero_detection_frames=[r['frame_index'] for r in rows if not r['detections']],
        total_boxes=sum(r['detections'] for r in rows),total_visible=sum(r['visible'] for r in rows),frames=rows)
    (out/'sequence_predictions.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    # Frame slider also allows inspecting missed/false detections without re-running the model.
    compact=[{k:r[k] for k in ('frame_index','camera_index','detections','visible')} for r in rows]
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RaDelft 连续 100 帧 3D 框</title>
<style>body{{max-width:1440px;margin:auto;padding:24px;background:#0b1420;color:#e1ebf5;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}}a{{color:#83dcf1}}video,img{{width:100%;height:auto}}.card{{background:#172539;border:1px solid #354b64;padding:20px;margin:22px 0;border-radius:12px}}input{{width:100%}}button{{padding:8px 18px;background:#243c56;color:white;border:1px solid #6795b6;border-radius:8px;margin-right:10px}}code{{color:#9bddeb}}</style>
<h1>Scene6 · 连续 {len(rows)} 帧</h1><p>LiDAR 索引 {args.start}–{args.end}，工具箱时间轴显示 {args.start+1}–{args.end+1} / 2793。沿用 v4 与相机时间对齐；逐帧独立检测，未做跟踪、插帧或平滑，保留抖动、漏检、误检。相机取每个 LiDAR 时刻最近图像，因此原速为约10Hz，并非完整30Hz相机流。</p>
<p><a href="http://localhost:3400/">实际工具箱</a> · <a href="sequence_predictions.json">全部帧3D框、角点、投影参数</a> · <a href="job_completed.json">检测任务</a> · <a href="../index.html">单帧接入报告</a></p>
<div class="card"><h2>原速 · 10 秒</h2><video controls preload="metadata" poster="frames/000610.jpg" src="{full_path.name}"></video></div>
<div class="card"><h2>原图/投影对照与放大 · 半速20秒</h2><video controls preload="metadata" poster="review_0610.jpg" src="{review_path.name}"></video></div>
<div class="card"><h2>逐帧检查</h2><p id="label"></p><input id="slider" type="range" min="{args.start}" max="{args.end}" step="1" value="610"><button id="prev">上一帧</button><button id="next">下一帧</button><img id="frame" src="frames/000610.jpg"></div>
<p>分数阈值0.3；绿色≥0.7、橙色0.3–0.7。V=Vehicle，P=Pedestrian。标签没有跟踪ID，分数和框数量可能逐帧变化。模型结果为待审核候选，不能视为标注真值。</p>
<script>const rows={json.dumps(compact)};const slider=document.getElementById('slider');function show(){{let i=Number(slider.value);let r=rows[i-{args.start}];document.getElementById('frame').src='frames/'+String(i).padStart(6,'0')+'.jpg';document.getElementById('label').textContent=`LiDAR ${{i}} / Camera ${{r.camera_index}} · ${{r.detections}} 个3D框 · ${{r.visible}} 个入画`;}}slider.addEventListener('input',show);document.getElementById('prev').onclick=()=>{{slider.value=Math.max({args.start},Number(slider.value)-1);show();}};document.getElementById('next').onclick=()=>{{slider.value=Math.min({args.end},Number(slider.value)+1);show();}};show();</script></html>'''
    (out/'index.html').write_text(page,encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2),flush=True)


if __name__=='__main__':main()
