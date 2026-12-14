"""Run one real Toolbox detection job and export its exact 3D-to-camera projection."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]


def request(path, payload=None, method=None):
    data = json.dumps(payload).encode() if payload is not None else None
    with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8000'+path, data=data,
            headers={'Content-Type':'application/json'}, method=method), timeout=120) as response:
        return json.load(response)


def corners(box):
    size=np.array([box['size'][k] for k in 'xyz'])/2
    local=np.array([[1,1,1],[1,-1,1],[-1,-1,1],[-1,1,1],[1,1,-1],[1,-1,-1],[-1,-1,-1],[-1,1,-1]])*size
    from scipy.spatial.transform import Rotation
    rotation=Rotation.from_euler('xyz',[box.get('roll',0),box.get('pitch',0),box['yaw']]).as_matrix()
    return local@rotation.T+np.array([box['center'][k] for k in 'xyz'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--frame',type=int,default=610);args=parser.parse_args()
    out=ROOT/'reports/radelft_scene6_v4';out.mkdir(parents=True,exist_ok=True)
    project=request('/projects/current')['project'];sid=project['current_sequence_id'];index=args.frame
    before=request(f'/sequences/{sid}/frames/{index}')
    if not before['annotations']:
        job=request('/jobs/auto-label',dict(sequence_id=sid,model_name='PV-RCNN KITTI on RaDelft v4',
            model_profile_id='openpcdet_radelft_pv_rcnn_kitti',start_frame=index,end_frame=index,score_threshold=.3))
        for _ in range(120):
            job=request('/jobs/'+job['id'])
            if job['status'] in ('completed','failed','cancelled','paused'):break
            time.sleep(1)
        if job['status']!='completed':raise RuntimeError(job)
        (out/f'frame_{index:04d}_job.json').write_text(json.dumps(job,indent=2))
    detail=request(f'/sequences/{sid}/frames/{index}');cal=detail['calibration']
    assert cal['calibration_id']=='radelft_scene6_multisensor_v4'
    T=np.array(cal['camera_rgb_lidar_to_camera']);P=np.array(cal['camera_rgb_projection_matrix'])
    with urllib.request.urlopen('http://127.0.0.1:8000'+detail['asset_urls']['camera']['rgb']) as response:
        image_bytes=response.read()
    original=Image.open(io.BytesIO(image_bytes)).convert('RGB');image=original.copy();draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22);rows=[]
    for number,box in enumerate(detail['annotations']):
        points=corners(box);camera=points@T[:3,:3].T+T[:3,3];q=np.column_stack([camera,np.ones(8)])@P.T
        uv=q[:,:2]/q[:,2:3];valid=camera[:,2]>.1
        if not valid.all():visible=False
        else:visible=uv[:,0].max()>0 and uv[:,0].min()<image.width and uv[:,1].max()>0 and uv[:,1].min()<image.height
        row=dict(**box,corners_lidar_header=points.tolist(),corners_camera=camera.tolist(),pixels=uv.tolist(),intersects_image=bool(visible))
        rows.append(row)
        if not visible:continue
        color=(45,245,120) if box['score']>=.7 else (255,185,45)
        for a,b in EDGES:draw.line([tuple(uv[a]),tuple(uv[b])],fill=color,width=4)
        x=max(4,float(uv[:,0].min()));y=max(40,float(uv[:,1].min())-28-28*(number%3))
        text=f"{box['id']}  {box['score']:.3f}"
        rect=draw.textbbox((x,y),text,font=font);draw.rectangle((rect[0]-3,rect[1]-3,rect[2]+3,rect[3]+3),fill=(8,16,24));draw.text((x,y),text,font=font,fill=color)
    overlay=out/f'frame_{index:04d}_camera_boxes.png';image.save(overlay)
    vehicles=[r for r in rows if r['intersects_image'] and r['class_name'] in ('Vehicle','Car')]
    if vehicles:
        primary=max(vehicles,key=lambda r:r['score']);pixels=np.array(primary['pixels']);lo=pixels.min(axis=0);hi=pixels.max(axis=0)
        crop=(max(0,int(lo[0])-100),max(0,int(lo[1])-110),min(image.width,int(hi[0])+100),min(image.height,int(hi[1])+100))
        tile=image.crop(crop);tile.resize((tile.width*3,tile.height*3)).save(out/f'frame_{index:04d}_primary_vehicle.png')
    # Enlarged vehicle area; preserve aspect ratio and mark it explicitly.
    inimage=[r for r in rows if r['intersects_image']]
    if inimage:
        alluv=np.concatenate([r['pixels'] for r in inimage]);lo=alluv.min(axis=0);hi=alluv.max(axis=0)
        crop=(max(0,int(lo[0])-100),max(0,int(lo[1])-80),min(image.width,int(hi[0])+100),min(image.height,int(hi[1])+100))
        enlarged=image.crop(crop);enlarged.resize((enlarged.width*2,enlarged.height*2)).save(out/f'frame_{index:04d}_camera_boxes_detail.png')
    with urllib.request.urlopen('http://127.0.0.1:8000'+detail['asset_urls']['lidar']) as response:
        points=np.frombuffer(response.read(),dtype=np.float32).reshape(-1,4)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,8),layout='constrained');mask=(points[:,0]>0)&(points[:,0]<50)&(abs(points[:,1])<18)
    ax.scatter(points[mask,1],points[mask,0],c=points[mask,2],s=.3,cmap='turbo',vmin=-2.5,vmax=2)
    for r in rows:
        p=np.array(r['corners_lidar_header']);loop=p[[0,1,2,3,0]];color='lime' if r['intersects_image'] else 'orange'
        ax.plot(loop[:,1],loop[:,0],c=color,lw=2);ax.text(r['center']['y'],r['center']['x'],r['id'],color='black',fontsize=9)
    ax.set(xlim=(18,-18),ylim=(0,50),xlabel='LiDAR y [m], left is positive',ylabel='LiDAR x [m], forward',title=f'RaDelft Scene6 / frame {index} / real PV-RCNN detections (score >=0.3)');ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.savefig(out/f'frame_{index:04d}_lidar_bev.png',dpi=160);plt.close(fig)
    checkpoint=ROOT/'services/workers/base/ckpts/openpcdet/pv_rcnn_kitti.pth'
    result=dict(frame_index=index,camera_index=detail['camera']['rgb']['index'],sequence_id=sid,
        calibration_id=cal['calibration_id'],calibration_sha256=cal['calibration_sha256'],
        model='OpenPCDet PV-RCNN pretrained KITTI; no manual box changes',checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        score_threshold=.3,detections=len(rows),projected_in_image=sum(r['intersects_image'] for r in rows),
        camera_time_alignment=cal['motion_alignment'],static_T=cal['camera_rgb_static_lidar_to_camera'],effective_camera_T=T.tolist(),P=P.tolist(),
        boxes=rows,original_image_sha256=hashlib.sha256(image_bytes).hexdigest(),
        note='Predictions are model proposals, not ground-truth annotations. No 2D boxes were used to fit or move the 3D boxes.')
    (out/f'frame_{index:04d}_projection.json').write_text(json.dumps(result,indent=2))
    (out/f'frame_{index:04d}_api.json').write_text(json.dumps(detail,indent=2))
    request('/projects/current/ui-state',dict(active_menu='show',frame_index=index,selected_model_profile_id='openpcdet_radelft_pv_rcnn_kitti',score_threshold=.3),method='PATCH')
    print(json.dumps({k:v for k,v in result.items() if k not in ('boxes','static_T','effective_camera_T','P')},indent=2),flush=True)


if __name__=='__main__':main()
