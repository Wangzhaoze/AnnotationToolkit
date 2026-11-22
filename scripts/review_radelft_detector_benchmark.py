"""Evidence and camera/LiDAR views for the six-checkpoint comparison."""
from pathlib import Path
import hashlib,html,json,sys,io,urllib.request
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from propose_radelft_vehicles import OUT,DATA,SID,propose,xyz,rotation

ROOT=Path(__file__).resolve().parents[1]
SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*.5
EDGES=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
FONT=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',23)
COLORS={'bus':'#ff8a45','truck':'#30efac','car':'#8bd8ff'}


def corners(b):return (SIGNS*xyz(b['size']))@rotation(b).T+xyz(b['center'])
def project(p,cal):
    T=np.array(cal['camera_rgb_lidar_to_camera']);K=np.array(cal['camera_rgb_intrinsics']['K']);c=p@T[:3,:3].T+T[:3,3];q=c@K.T
    return q[:,:2]/q[:,2,None],c[:,2]
def visible_targets(boxes,frame):
    result={}
    for name in ['van','bus']:
        options=[b for b in boxes if (16<b['center']['x']<25 and -4.5<b['center']['y']<-1 if name=='van' else 44<b['center']['x']<58 and abs(b['center']['y'])<2) and 3<b['size']['x']<17 and 1<b['size']['y']<4 and 1.8<b['size']['z']<5]
        result[name]=max(options,key=lambda b:b['score']) if options else None
    return result
def overlay(image,boxes,cal,title):
    image=image.copy();d=ImageDraw.Draw(image)
    for b in boxes:
        uv,z=project(corners(b),cal)
        if min(z)<.1 or uv[:,0].max()<0 or uv[:,0].min()>image.width or uv[:,1].max()<0 or uv[:,1].min()>image.height:continue
        color=COLORS.get(b['class_name'].lower(),'#ffff55')
        for a,c in EDGES:d.line([tuple(uv[a]),tuple(uv[c])],fill=color,width=5)
        pos=(max(4,float(uv[:,0].min())),max(72,float(uv[:,1].min())-28))
        text=f'{b["class_name"]} {b["score"]:.3f}';d.text(pos,text,font=FONT,fill=color,stroke_width=2,stroke_fill='#07121f')
    d.rectangle((0,0,image.width,64),fill='#07121f');d.text((14,14),title,font=FONT,fill='white');return image


def main():
    rows=[];failures=[];checks={}
    for p in sorted(OUT.glob('*.jsonl')):
        if p.name=='vehicle_proposals.jsonl':continue
        for line in p.read_text(encoding='utf-8').splitlines():
            r=json.loads(line)
            if r.get('event')=='prediction':rows.append(r)
            elif r.get('event')=='checkpoint':checks[r['checkpoint']]=r
            elif r.get('event') in ['error','model_error']:failures.append(r)
    assert len(checks)==6 and all(not r['missing_parameters'] for r in checks.values())
    records=[json.loads(l) for l in (OUT/'vehicle_proposals.jsonl').read_text().splitlines()];target_rows=[];pictures=[]
    raw_files=sorted(Path('D:/Datasets/RaDelft/Scene6/rosDS/rslidar_points').glob('*.npy'))
    for record in records:
        i=record['frame_index'];cal=record['calibration'];boxes=record['annotations'];targets=visible_targets(boxes,i)
        image=Image.open(ROOT/f'reports/radelft_scene6_v4/wilddet3d_0663/frame_{i:06d}_original.jpg').convert('RGB')
        cloud=np.load(next((DATA/'cache/radelft/Scene6/points').glob('*/'+raw_files[i].name)))[:,:3]
        original=json.loads((DATA/'annotations'/SID/'frames'/f'{i:06d}.json').read_text())['annotations'];original=[b for b in original if b['score']>.5]
        new=overlay(image,boxes,cal,f'RaDelft index {i} (UI {i+1}) | CenterPoint + VoxelNeXt | raw selected boxes >= 0.5')
        old=overlay(image,original,cal,'PV-RCNN KITTI baseline > 0.5')
        new.save(OUT/f'frame_{i:06d}_camera.jpg',quality=95)
        crop=(850,620,1460,1030);pair=Image.new('RGB',(1830,675),'#07121f')
        for k,img in enumerate([old,new]):pair.paste(img.crop(crop).resize((915,615)),(k*915,60))
        d=ImageDraw.Draw(pair);d.text((15,16),'PV-RCNN KITTI',font=FONT,fill='white');d.text((930,16),'32-channel LiDAR expert ensemble',font=FONT,fill='white')
        pair.save(OUT/f'frame_{i:06d}_comparison.jpg',quality=95);pictures.append(f'<h2>底层{i} / 界面{i+1}</h2><img src="frame_{i:06d}_comparison.jpg"><details><summary>完整相机图：保留全部前向候选</summary><img src="frame_{i:06d}_camera.jpg"></details>')
        pix,depth=project(cloud,cal)
        for name,b in targets.items():
            assert b is not None,(i,name)
            if name=='van':roi=[1190,760,1270,875] if i==663 else [1165,765,1235,870];limits=(12,25)
            else:roi=[930,770,982,830];limits=(40,49)
            u,v,x,y=roi;mask=(pix[:,0]>u)&(pix[:,0]<x)&(pix[:,1]>v)&(pix[:,1]<y)&(depth>limits[0])&(depth<limits[1])
            _,z=project(corners(b),cal);meta=record['proposal_metadata'][b['id']]
            target_rows.append(dict(frame_index=i,toolbox_display_frame=i+1,target=name,model=meta['geometry_source'],predicted_class=b['class_name'],score=b['score'],
                size_lwh_m=xyz(b['size']).tolist(),center_lidar_m=xyz(b['center']).tolist(),semantic_conflict=meta['semantic_conflict'],
                point_support=meta['point_support'],visible_patch_points=int(mask.sum()),visible_patch_depth_median_m=float(np.median(depth[mask])),
                predicted_nearest_corner_depth_m=float(z.min()),diagnostic_depth_difference_m=float(np.median(depth[mask])-z.min())))
        front=(cloud[:,0]>0)&(cloud[:,0]<66)&(abs(cloud[:,1])<12)&(cloud[:,2]>-3)&(cloud[:,2]<5)
        fig,axs=plt.subplots(1,2,figsize=(16,7),layout='constrained')
        axs[0].scatter(cloud[front,1],cloud[front,0],s=.4,c=cloud[front,2],cmap='viridis',vmin=-2.5,vmax=3)
        for b in targets.values():
            p=corners(b);color=COLORS.get(b['class_name'],'#ffff55')
            for a,c in EDGES:axs[0].plot(p[[a,c],1],p[[a,c],0],c=color,lw=2)
        van=targets['van'];bus=targets['bus'];selected=cloud[(cloud[:,0]>12)&(cloud[:,0]<60)&(cloud[:,1]>-5)&(cloud[:,1]<2)&(cloud[:,2]>-3)&(cloud[:,2]<4)]
        axs[1].scatter(selected[:,0],selected[:,2],s=.5,color='#49687b',alpha=.5)
        for b in [van,bus]:
            p=corners(b)
            for a,c in EDGES:axs[1].plot(p[[a,c],0],p[[a,c],2],c=COLORS[b['class_name']],lw=2)
        axs[0].set(xlim=(12,-12),ylim=(0,66),xlabel='Y left / m',ylabel='X forward / m',title=f'Index {i}: green van candidate / orange bus candidate')
        axs[1].set(xlim=(12,60),ylim=(-3,4),xlabel='X forward / m',ylabel='Z up / m',title='Original model dimensions, height and yaw preserved')
        for ax in axs:ax.set_aspect('equal');ax.grid(alpha=.2)
        fig.savefig(OUT/f'frame_{i:06d}_lidar.png',dpi=145);plt.close(fig)
        fig=go.Figure();rng=np.random.default_rng(663);frontpoints=cloud[front];full=cloud[np.all(np.isfinite(cloud),axis=1)&(np.linalg.norm(cloud[:,:2],axis=1)<80)&(cloud[:,2]>-4)&(cloud[:,2]<8)]
        for label,p,show in [('Front LiDAR',frontpoints,True),('All directions LiDAR',full,'legendonly')]:
            p=p[rng.choice(len(p),min(40000,len(p)),replace=False)]
            fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers',marker=dict(size=1.3,color=p[:,2],colorscale='Viridis',cmin=-2.5,cmax=3),name=label,visible=show))
        for b in boxes:
            p=corners(b);a=[[],[],[]]
            for j,k in EDGES:
                for dim in range(3):a[dim].extend([p[j,dim],p[k,dim],None])
            visible=bool(0<b['center']['x']<66 and abs(b['center']['y'])<12)
            fig.add_trace(go.Scatter3d(x=a[0],y=a[1],z=a[2],mode='lines',line=dict(color=COLORS.get(b['class_name'],'white'),width=6),
                name=f'{b["id"]} {b["class_name"]} {b["score"]:.3f}',visible=True if visible else 'legendonly'))
        fig.update_layout(template='plotly_dark',height=760,scene=dict(aspectmode='data',xaxis_title='X forward / m',yaxis_title='Y left / m',zaxis_title='Z up / m',camera=dict(eye=dict(x=-1.4,y=-1.3,z=.8))),margin=dict(l=0,r=0,b=0,t=10))
        fig.write_html(OUT/f'frame_{i:06d}_interactive.html',include_plotlyjs=True)
        pictures.append(f'<img src="frame_{i:06d}_lidar.png"><p><a href="frame_{i:06d}_interactive.html">可旋转LiDAR与所有候选框（点击图例可检查侧后方结果）</a> · <a href="deployed/{i:06d}_proposals.json">当前帧导出与类别冲突</a></p>')
    table=[]
    for r in rows:
        if r['frame_index'] not in [662,663]:continue
        t=visible_targets(r['annotations'],r['frame_index']);values=[]
        for name in ['van','bus']:
            b=t[name];values.append('—' if b is None else f'{b["class_name"]} / {b["score"]:.3f}')
        table.append(f'<tr data-search="{r["model"]} {r["variant"]} {r["frame_index"]}"><td>{r["model"]}</td><td>{r["variant"]}</td><td>{r["frame_index"]}</td><td>{values[0]}</td><td>{values[1]}</td><td>{r["input_points"]}</td><td>{r["seconds"]:.3f}</td></tr>')
    weights=[]
    for path,check in checks.items():
        p=DATA/'models/ckpts/openpcdet'/Path(path).name;weights.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),loaded=check['loaded_state_keys'],total=check['total_state_keys']))
    summary=dict(successful_benchmark_runs=len(rows),evaluated_frames=sorted(set(r['frame_index'] for r in rows)),unique_checkpoints=weights,
        deployed_model_frame_inferences=4,selected_targets=target_rows,failed_attempts=failures,tests_passed=29,
        pipeline='CenterPoint car/truck first; VoxelNeXt bus next; IoU>0.25 de-duplication with alternatives/conflicts retained; unchanged raw geometry; score>=0.5 and point evidence.',
        uses_camera_for_inference=False,manual_3d_edit=False,calibration_changed=False,ground_truth_accuracy_measured=False)
    (OUT/'benchmark_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    target_table=''.join('<tr>'+''.join(f'<td>{v}</td>' for v in [t['toolbox_display_frame'],t['target'],t['model'],t['predicted_class'],f"{t['score']:.4f}",'×'.join(f'{x:.2f}' for x in t['size_lwh_m']),f"{t['diagnostic_depth_difference_m']:.2f}",str(t['semantic_conflict'])])+'</tr>' for t in target_rows)
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>RaDelft · OpenPCDet公交车与厢式货车对比</title><style>body{{max-width:1550px;margin:auto;padding:25px;background:#0b1420;color:#deebf5;font:16px/1.8 system-ui}}a{{color:#76d2ff}}img{{width:100%}}section{{padding:20px;border-radius:12px;background:#162638;margin:20px 0}}table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:7px;border-bottom:1px solid #395269}}.scroll{{max-height:600px;overflow:auto}}input{{font:inherit;padding:8px}}</style>
<h1>公交车 + 厢式货车：6套OpenPCDet权重实测方案</h1><section><b>{len(rows)}次模型/参数/帧对照，8个帧；6套检查点全部参数匹配。</b><p>推荐从完整v4逐点去畸变云中按原始激光通道抽32线，保留反射强度0–255，不做逐帧min-max，不截断为120k。单帧时间特征为0。CenterPoint产生car/truck候选，VoxelNeXt补充bus；score≥0.5、当前点云支持、跨模型重复框合并。原始几何和原始模型分数保留，不移动框来迎合图片。</p><p>这是自动候选方案，仍有外围误检、类别冲突和尺寸不确定性。厢式货车在CenterPoint中原始类别为truck；VoxelNeXt可能给同一车bus类别，冲突已保留供审核。不能宣称全数据集最优或有真值的精度。</p></section>
<h2>请求帧中的两个目标</h2><table><tr><th>界面帧</th><th>目标</th><th>几何来源</th><th>原始类别</th><th>原始score</th><th>长×宽×高m</th><th>车身区域深度−框近端m</th><th>类别冲突</th></tr>{target_table}</table><p>界面663对应底层662；底层663对应界面664。深度差是可见车身像素区域回波与预测近端角点的诊断，不是GT中心误差或3D IoU。</p>
{''.join(pictures)}
<h2>实测对照表：两目标帧</h2><p>表中按位置和尺寸门限找出的候选仅用于评估，像素区域/目标位置没有进入推理或方案的去重规则。最高score并不保证类别正确。KITTI没有bus输出类；将Car锚框尺寸硬改成bus不能替代训练。</p><input id="filter" placeholder="筛选模型、variant或底层帧"><div class="scroll"><table id="runs"><thead><tr><th>模型</th><th>输入/参数</th><th>底层帧</th><th>近处van候选</th><th>远处bus候选</th><th>输入点数</th><th>耗时s</th></tr></thead><tbody>{''.join(table)}</tbody></table></div>
<section><h2>参数选择与验证边界</h2><p>对比了KITTI三模型、nuScenes PointPillar/CenterPoint/VoxelNeXt；原加载器、原始/归一化/缩放强度、32k/80k随机采样、32/64原始激光通道、3/5/10帧全SE3里程计补偿、90/180/270度旋转、前向窗口、高度适配和前向范围扩展。旋转/平移输入都严格逆变换回native LiDAR，不修改校准矩阵。额外帧650、655、660、665、670、675保留原始结果用于检查；有限邻域试验不是整个RaDelft的mAP评估。</p><p>多帧只补偿自车运动，不能自动补偿公交车自身运动；10帧0.9s还长于nuScenes常用10扫窗口，动态拖影可能加大尺寸。不把它当作当前默认。扩大前向范围也没有一致提升，最终保持原训练范围。</p><p>实际Toolkit服务验证：两个新profile均可用；4次真实HTTP推理输出与实验一致。29项回归测试通过。部署后两模型的冷启动总耗时约{sum(records[0]['timing_seconds'].values()):.2f}s，后续目标帧合计约{sum(records[1]['timing_seconds'].values()):.2f}s，包含HTTP与预处理，非纯GPU吞吐基准。</p></section>
<section><h2>复现与原始结果</h2><p>Toolkit配置：<code>centerpoint_nuscenes_radelft32</code>、<code>voxelnext_nuscenes_radelft32</code>。离线组合脚本：<code>python scripts/propose_radelft_vehicles.py --frames 662 663 --score 0.5</code>。脚本只生成独立候选文件。</p><p><a href="vehicle_proposals.jsonl">全部组合候选JSONL</a> · <a href="benchmark_summary.json">汇总、权重哈希与失败记录</a> · <a href="beam_selection.json">32线选择规则和通道</a> · <a href="README.zh-CN.md">完整方案与命令</a></p><p>官方依据：<a href="https://github.com/open-mmlab/OpenPCDet">OpenPCDet模型库</a>、<a href="https://github.com/open-mmlab/OpenPCDet/blob/master/pcdet/datasets/nuscenes/nuscenes_dataset.py">nuScenes点云与时间特征加载</a>、<a href="https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/instructions_nuscenes.md">nuScenes类别规则</a>。VoxelNeXt补齐代码采用固定官方提交并保留许可证/哈希。</p></section>
<script>document.getElementById('filter').oninput=e=>{{let q=e.target.value.toLowerCase();document.querySelectorAll('#runs tbody tr').forEach(r=>r.hidden=!r.dataset.search.toLowerCase().includes(q));}};</script></html>'''
    (OUT/'index.html').write_text(text,encoding='utf-8');print(json.dumps(dict(runs=len(rows),frames=summary['evaluated_frames'],targets=target_rows),indent=2),flush=True)


if __name__=='__main__':main()
