"""Disambiguate UI frame 663 with an explicitly marked 2D-box prompt trial."""
from pathlib import Path
import json,shutil
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from review_radelft_wilddet3d import OUT,DATA,ROOT,EDGES,ORANGE,corners,project,_camera_box_to_lidar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def main():
    source=ROOT/'reports/radelft_scene6_v4/wilddet3d_0662'
    raw=json.loads((source/'geometric_van_raw.json').read_text());pred=raw['boxes'][0]
    detail=json.loads((OUT/'frame_000662_api_before.json').read_text());cal=detail['calibration'];T=np.array(cal['camera_rgb_lidar_to_camera']);K=np.array(cal['camera_rgb_intrinsics']['K'])
    box=dict(id='wilddet3d-662-geometric',class_name='Vehicle',score=pred['score'],source_model='WildDet3D Geometric Prompt',
             camera_detection=dict(**pred,camera_only=True,manual_2d_prompt=True),**_camera_box_to_lidar(np.array(pred['box3d_camera_wlh_qwxyz']),T))
    pts=corners(box);uv,_=project(pts,T,K)
    image=Image.open(OUT/'frame_000662_original.jpg').convert('RGB');draw=ImageDraw.Draw(image);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',25)
    for a,b in EDGES:draw.line([tuple(uv[a]),tuple(uv[b])],fill=ORANGE,width=6)
    draw.rectangle(raw['input']['box'],outline='#67c8ff',width=3)
    draw.rectangle((0,0,image.width,65),fill='#09131e');draw.text((15,15),'Toolbox frame 663 (index 662) | MANUAL 2D prompt -> model 3D, no LiDAR fitting',font=font,fill=ORANGE)
    image.save(OUT/'camera_toolbox_display663.jpg',quality=95)
    image.crop((970,570,1450,1010)).resize((960,880)).save(OUT/'camera_toolbox_display663_detail.jpg',quality=95)
    file=sorted(Path('D:/Datasets/RaDelft/Scene6/rosDS/rslidar_points').glob('*.npy'))[662]
    cloud=np.load(next((DATA/'cache/radelft/Scene6/points').glob('*/'+file.name)))[:,:3]
    pixels,z=project(cloud,T,K);patch=(pixels[:,0]>1165)&(pixels[:,0]<1235)&(pixels[:,1]>765)&(pixels[:,1]<870)&(z>8)&(z<25)
    near=float((pts@T[:3,:3].T+T[:3,3])[:,2].min());median=float(np.median(z[patch]))
    crop=cloud[(cloud[:,0]>8)&(cloud[:,0]<27)&(cloud[:,1]>-6)&(cloud[:,1]<-.5)&(cloud[:,2]>-2.5)&(cloud[:,2]<2)]
    fig,axs=plt.subplots(1,2,figsize=(13,6),layout='constrained')
    axs[0].scatter(crop[:,1],crop[:,0],s=1,c=crop[:,2],cmap='viridis');axs[1].scatter(crop[:,0],crop[:,2],s=1,c='#4f6472')
    for a,b in EDGES:
        axs[0].plot(pts[[a,b],1],pts[[a,b],0],c=ORANGE,lw=2);axs[1].plot(pts[[a,b],0],pts[[a,b],2],c=ORANGE,lw=2)
    axs[0].set(xlim=(-.5,-6),ylim=(8,27),xlabel='Y left / m',ylabel='X forward / m',title='UI frame663: raw model cuboid')
    axs[1].set(xlim=(8,27),ylim=(-2.5,2),xlabel='X forward / m',ylabel='Z up / m',title='Side view: no ground or depth fitting')
    for ax in axs:ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.savefig(OUT/'lidar_toolbox_display663.png',dpi=140);plt.close(fig)
    fig=go.Figure(go.Scatter3d(x=crop[:,0],y=crop[:,1],z=crop[:,2],mode='markers',marker=dict(size=1.5,color=crop[:,2],colorscale='Viridis'),name='LiDAR index662'))
    edges=[[],[],[]]
    for a,b in EDGES:
        for axis in range(3):edges[axis].extend([pts[a,axis],pts[b,axis],None])
    fig.add_trace(go.Scatter3d(x=edges[0],y=edges[1],z=edges[2],mode='lines',line=dict(color=ORANGE,width=7),name='WildDet3D: 2D prompt only'))
    fig.update_layout(template='plotly_dark',height=700,scene=dict(aspectmode='data',xaxis_title='X forward / m',yaxis_title='Y left / m',zaxis_title='Z up / m',camera=dict(eye=dict(x=-1.5,y=-1.6,z=.75))))
    fig.write_html(OUT/'toolbox_display663_lidar_interactive.html',include_plotlyjs=True)
    dims=[box['size'][a] for a in 'xyz'];metrics=dict(frame_index=662,toolbox_display_frame=663,mode='geometric: van',
        automatic_detection=False,manual_2d_prompt=raw['input']['box'],manual_3d_edit=False,lidar_used_for_inference=False,
        size_lwh_m=dims,body_patch_depth_median_m=median,predicted_nearest_corner_depth_m=near,diagnostic_depth_difference_m=median-near,
        automatic_text_prompt_trial='No credible vehicle match for the requested van; raw outputs retained separately.',target_annotation=box)
    (OUT/'toolbox_display663_target.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    for name in ['geometric_van_raw.json','geometric_van_request.json','geometric_van_inference.log']:shutil.copy2(source/name,OUT/f'frame662_{name}')
    entry=OUT/'index.html';text=entry.read_text(encoding='utf-8')
    if 'id="ui-frame663"' not in text:
        section=f'''<section id="ui-frame663"><h2>帧号核对：Toolkit显示663，对应底层索引662</h2><p>该相邻帧的整图文字提示没有获得可信的目标框，不能把底层663的成功结果当成界面663的成功结果。因此单独补做框提示试验：人工只提供像素框[1085,699,1318,922]，由WildDet3D生成3D；未用LiDAR或人工移动3D框。该模式属于辅助标注，不是全自动检测。</p><p>长×宽×高 {dims[0]:.2f}×{dims[1]:.2f}×{dims[2]:.2f}m；可见车身区域回波深度与预测近端相差约{median-near:.2f}m，仍有深度偏差。</p><img src="camera_toolbox_display663_detail.jpg"><img src="lidar_toolbox_display663.png"><p><a href="toolbox_display663_lidar_interactive.html">旋转查看界面663帧的LiDAR与3D框</a> · <a href="camera_toolbox_display663.jpg">完整相机图</a> · <a href="toolbox_display663_target.json">参数和模式说明</a></p></section>'''
        text=text.replace('<h2>与原LiDAR检测对比',section+'<h2>底层663帧：与原LiDAR检测对比',1);entry.write_text(text,encoding='utf-8')
    print(json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
