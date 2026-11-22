"""Render unmodified monocular predictions in camera and native LiDAR space."""
from pathlib import Path
import hashlib,html,json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'services/workers/base'))
from WildDet3D.infer import _camera_box_to_lidar

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/radelft_scene6_v4/wilddet3d_0663'
DATA=Path('D:/Datasets/RaDelft/annotation_v1');SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a'
EDGES=[(0,1),(1,5),(5,4),(4,0),(0,2),(1,3),(4,6),(5,7),(2,3),(3,7),(7,6),(6,2)]
SIGNS=np.array([[1,-1,-1],[1,1,-1],[-1,-1,-1],[-1,1,-1],[1,-1,1],[1,1,1],[-1,-1,1],[-1,1,1]])*.5
ORANGE='#ff981e';GREEN='#29d990'


def corners(box):
    r=Rotation.from_euler('xyz',[box.get('roll',0),box.get('pitch',0),box['yaw']]).as_matrix()
    return (SIGNS*np.array([box['size'][a] for a in 'xyz']))@r.T+np.array([box['center'][a] for a in 'xyz'])


def project(points,T,K):
    camera=points@T[:3,:3].T+T[:3,3];q=camera@K.T
    return q[:,:2]/q[:,2:3],camera[:,2]


def iou(a,b):
    a=np.array(a);b=np.array(b);wh=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0)
    intersection=np.prod(wh);return float(intersection/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection+1e-9))


def main():
    detail=json.loads((OUT/'frame_000663_api_before.json').read_text());raw=json.loads((OUT/'van_truck_raw.json').read_text())
    cal=detail['calibration'];T=np.asarray(cal['camera_rgb_lidar_to_camera']);inv=np.linalg.inv(T);K=np.array(cal['camera_rgb_intrinsics']['K'])
    image=Image.open(OUT/'frame_000663_original.jpg').convert('RGB');font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
    # This visual reference only identifies the requested object, never fits its 3D box.
    reference_roi=[1090,690,1355,930]
    index=max(range(len(raw['boxes'])),key=lambda i:iou(raw['boxes'][i]['box2d'],reference_roi))
    rows=[];errors=[]
    for i,pred in enumerate(raw['boxes']):
        box=dict(id=f'wilddet3d-663-{i}',class_name='Vehicle',source_model='WildDet3D Camera Only',
                 source_stage='detected',coord_frame='lidar',score=pred['score'],camera_detection=pred,
                 **_camera_box_to_lidar(np.array(pred['box3d_camera_wlh_qwxyz']),T))
        p=corners(box);expected=np.array(pred['corners_camera'])@inv[:3,:3].T+inv[:3,3]
        error=float(cdist(p,expected).min(axis=1).max());errors.append(error)
        uv,z=project(p,T,K)
        rows.append(dict(annotation=box,corners_lidar=p.tolist(),projected_pixels=uv.tolist(),corner_conversion_error_m=error))
    target=rows[index];box=target['annotation'];cp=np.array(target['corners_lidar']);uv=np.array(target['projected_pixels'])
    baseline=json.loads((DATA/'annotations'/SID/'frames/000663.json').read_text())['annotations'];baseline=[b for b in baseline if b['score']>.5]
    def overlay(boxes,color,title,include_2d=False):
        result=image.copy();draw=ImageDraw.Draw(result)
        for b in boxes:
            pixels,depth=project(corners(b),T,K)
            if min(depth)<.1:continue
            for a,c in EDGES:draw.line([tuple(pixels[a]),tuple(pixels[c])],fill=color,width=6)
        draw.rectangle((0,0,image.width,65),fill='#09131e');draw.text((18,16),title,font=font,fill=color)
        if include_2d:
            draw.rectangle(raw['boxes'][index]['box2d'],outline='#52bdff',width=3)
            draw.text((1090,640),'WildDet3D van | 2D 0.86 / 3D 0.81',font=font,fill=ORANGE,stroke_width=2,stroke_fill='#06101b')
        return result
    camera=overlay([box],ORANGE,'WildDet3D camera-only: orange = raw 3D cuboid; blue = predicted 2D box',True)
    camera.save(OUT/'camera_wilddet3d_000663.jpg',quality=95)
    original=overlay(baseline,GREEN,'PV-RCNN KITTI baseline: score > 0.5')
    original.save(OUT/'camera_pvrcnn_000663.jpg',quality=95)
    crop=(950,550,1510,1030)
    a=original.crop(crop).resize((840,720));b=camera.crop(crop).resize((840,720));panel=Image.new('RGB',(1680,790),'#09131e')
    panel.paste(a,(0,70));panel.paste(b,(840,70));draw=ImageDraw.Draw(panel)
    draw.text((20,18),'PV-RCNN LiDAR baseline',font=font,fill=GREEN);draw.text((860,18),'WildDet3D camera-only (unmodified 3D)',font=font,fill=ORANGE)
    panel.save(OUT/'camera_target_comparison.jpg',quality=95)
    source=sorted(Path('D:/Datasets/RaDelft/Scene6/rosDS/rslidar_points').glob('*.npy'))[663]
    paths=list((DATA/'cache/radelft/Scene6/points').glob('*/'+source.name));assert len(paths)==1
    points=np.load(paths[0]);xyz=points[:,:3];mask=(xyz[:,0]>6)&(xyz[:,0]<28)&(xyz[:,1]>-8)&(xyz[:,1]<4)&(xyz[:,2]>-2.6)&(xyz[:,2]<3)
    cloud=xyz[mask];local=(xyz-np.array([box['center'][a] for a in 'xyz']))@Rotation.from_euler('xyz',[box['roll'],box['pitch'],box['yaw']]).as_matrix()
    size=np.array([box['size'][a] for a in 'xyz']);inside=np.all(np.abs(local)<=size/2,axis=1)
    pix,depth=project(xyz,T,K)
    # Visible van body patch, excludes the lamp post. Diagnostic only, not GT.
    body=(pix[:,0]>1190)&(pix[:,0]<1270)&(pix[:,1]>760)&(pix[:,1]<875)&(depth>8)&(depth<25)
    body_depth=depth[body];near_model=float((cp@T[:3,:3].T+T[:3,3])[:,2].min())
    metrics=dict(frame_index=663,toolbox_display_frame=664,camera_frame_index=detail['camera']['rgb']['index'],
        reference_roi_for_identification_only=reference_roi,selected_raw_prediction_index=index,raw_predictions=len(rows),
        target_dimensions_lwh_m=size.tolist(),target_lidar_center_m=[box['center'][a] for a in 'xyz'],
        target_lidar_rpy_degrees=np.rad2deg([box['roll'],box['pitch'],box['yaw']]).tolist(),
        points_inside_predicted_cuboid=int(inside.sum()),body_patch_lidar_points=int(body.sum()),
        visible_body_patch_depth_median_m=float(np.median(body_depth)),predicted_nearest_corner_camera_depth_m=near_model,
        diagnostic_depth_difference_m=float(np.median(body_depth)-near_model),
        maximum_upstream_corner_conversion_error_m=max(errors),camera_only=True,lidar_used_for_inference=False,
        box_fitted_or_moved_to_match_lidar=False,calibration_sha256=cal['calibration_sha256'],
        camera_image_sha256=hashlib.sha256((OUT/'frame_000663_original.jpg').read_bytes()).hexdigest(),
        caveat='Body patch depth difference is a diagnostic, not ground-truth center error, 3D IoU, or a calibration measurement.')
    assert max(errors)<1e-4
    fig,axs=plt.subplots(1,2,figsize=(16,7),layout='constrained',facecolor='#0b1420')
    for ax in axs:
        ax.set_facecolor('#0b1420');ax.tick_params(colors='white');ax.grid(alpha=.18);ax.xaxis.label.set_color('white');ax.yaxis.label.set_color('white');ax.title.set_color('white')
    axs[0].scatter(cloud[:,1],cloud[:,0],c=cloud[:,2],s=.5,cmap='viridis',vmin=-2,vmax=2)
    axs[1].scatter(cloud[:,0],cloud[:,2],c='#a4cbe0',s=.6,alpha=.45)
    for x,y in EDGES:
        axs[0].plot(cp[[x,y],1],cp[[x,y],0],color=ORANGE,lw=2)
        axs[1].plot(cp[[x,y],0],cp[[x,y],2],color=ORANGE,lw=2)
    axs[0].set(xlim=(4,-8),ylim=(6,28),xlabel='LiDAR Y / m (left +)',ylabel='LiDAR X / m (forward +)',title='Bird eye: unmodified WildDet3D cuboid')
    axs[1].set(xlim=(8,25),ylim=(-2.6,3),xlabel='LiDAR X / m',ylabel='LiDAR Z / m',title='Side view: depth / height / tilt remain visible')
    for ax in axs:ax.set_aspect('equal')
    fig.savefig(OUT/'lidar_bev_side_000663.png',dpi=150,facecolor=fig.get_facecolor());plt.close(fig)
    fig=go.Figure();rng=np.random.default_rng(663);sample=cloud[rng.choice(len(cloud),min(len(cloud),25000),replace=False)]
    fig.add_trace(go.Scatter3d(x=sample[:,0],y=sample[:,1],z=sample[:,2],mode='markers',marker=dict(size=1.4,color=sample[:,2],colorscale='Viridis',cmin=-2,cmax=2,opacity=.7),name='Deskewed LiDAR (header time)'))
    def trace_box(p,name,color,visible=True):
        edges=[[],[],[]]
        for a,b in EDGES:
            for axis in range(3):edges[axis].extend([p[a,axis],p[b,axis],None])
        fig.add_trace(go.Scatter3d(x=edges[0],y=edges[1],z=edges[2],mode='lines',line=dict(color=color,width=7),name=name,visible=visible))
    trace_box(cp,'WildDet3D van: RAW monocular 3D',ORANGE)
    for b in baseline:
        if np.linalg.norm(np.array([b['center'][a] for a in 'xyz'])-np.array([box['center'][a] for a in 'xyz']))<12:
            trace_box(corners(b),'PV-RCNN '+b['id'],GREEN,'legendonly')
    fig.update_layout(template='plotly_dark',height=730,margin=dict(l=0,r=0,t=30,b=0),legend=dict(x=0,y=1),
        scene=dict(aspectmode='data',xaxis_title='X forward / m',yaxis_title='Y left / m',zaxis_title='Z up / m',
                   camera=dict(eye=dict(x=-1.5,y=-1.6,z=.75))),title='Rotate / zoom: the same raw camera cuboid in LiDAR')
    interactive=fig.to_html(full_html=False,include_plotlyjs=True)
    result=dict(metrics=metrics,target_annotation=box,all_predictions=rows,calibration=cal,review_status='automatic_unreviewed')
    (OUT/'projection_results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    dims=' × '.join(f'{v:.2f}' for v in size);center=', '.join(f'{v:.2f}' for v in metrics['target_lidar_center_m'])
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Scene6 frame663 · WildDet3D</title>
<style>body{{max-width:1500px;margin:auto;padding:24px;background:#0b1420;color:#dfebf5;font:17px/1.8 system-ui}}a{{color:#72caff}}img{{width:100%}}section{{padding:20px;background:#142336;border-radius:12px;margin:20px 0}}code{{word-break:break-all}}</style>
<h1>Scene6 · 第663帧白色厢式货车 · WildDet3D单帧试验</h1>
<section>LiDAR零基索引663（Toolbox显示664/2793），对应相机索引1992。已有完整权重，文字提示<code>van / truck</code>，整张图片推理；没有人工2D框提示，也没有使用LiDAR深度输入。橙色为模型未经拟合的3D框，蓝色为其2D检测框。<p>长×宽×高：{dims} m；LiDAR中心：({center}) m。2D置信度{raw['boxes'][index]['score_2d']:.3f}，3D置信度{raw['boxes'][index]['score_3d']:.3f}；官方组合排序分数{raw['boxes'][index]['score']:.3f}，该分数可以超过1，不是概率。</p></section>
<h2>与原LiDAR检测对比：右侧白色厢式货车</h2><img src="camera_target_comparison.jpg"><h2>完整相机图像：同一个3D框</h2><img src="camera_wilddet3d_000663.jpg">
<h2>LiDAR中检查深度、高度和朝向</h2><img src="lidar_bev_side_000663.png">
<section>相机已检出目标，但单目3D仍需审核。当前框内有{metrics['points_inside_predicted_cuboid']}个点，点落入框内不能证明框边界正确。可见车身小区域共有{metrics['body_patch_lidar_points']}个回波，其中值相机深度{metrics['visible_body_patch_depth_median_m']:.2f}m；预测最近角点深度{near_model:.2f}m，相差约{metrics['diagnostic_depth_difference_m']:.2f}m。该差值只是深度偏移诊断，不能当作有真值的中心误差或3D IoU。LiDAR中的俯仰/横滚也保留模型原始结果，未强制贴地。</section>
{interactive}
<section><a href="projection_results.json">完整3D框、矩阵、点云核查和全部候选</a> · <a href="van_truck_raw.json">未经转换的官方模型输出</a> · <a href="frame_000663_original.jpg">原图</a><p>使用已接受v4校准和第663帧相机曝光时刻变换，保留完整旋转。与官方vis4d角点转换最大偏差{max(errors):.2e}m。当前LiDAR-only跟踪层和原始数据未改写；此页为独立实验。自动检测不是人工真值。</p></section></html>'''
    (OUT/'index.html').write_text(text,encoding='utf-8');print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':main()
