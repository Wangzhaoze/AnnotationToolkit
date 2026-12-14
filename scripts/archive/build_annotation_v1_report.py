"""Create the central dataset-version entry point after complete coverage/migration."""
from pathlib import Path
import json,hashlib,csv,os
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
TARGET=Path('D:/Datasets/RaDelft/annotation_v1')


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    coverage=load(TARGET/'annotations/Scene6_index.json');audit=load(TARGET/'odometry/Scene6/audit/audit.json')
    runtime=load(TARGET/'manifests/runtime_verification.json')
    assert coverage['completed_frames']==2793 and runtime['project_root']=='/annotation-v1'
    report=TARGET/'reports/annotation_v1';report.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader((TARGET/'exports/Scene6/frame_counts.csv').open(encoding='utf-8')));counts=np.array([int(r['box_count']) for r in rows])
    quality=list(csv.DictReader((TARGET/'odometry/Scene6/audit/quality_flags_by_lidar.csv').open(encoding='utf-8')))
    flag=np.array([r['review_required']=='True' for r in quality])
    fig,axes=plt.subplots(3,1,figsize=(14,10),layout='constrained')
    axes[0].plot(counts,lw=.8);axes[0].set(xlabel='LiDAR frame index',ylabel='3D proposals per frame',title='Scene6 full-frame detection coverage / score >=0.3');axes[0].grid(alpha=.2)
    names=list(coverage['class_counts']);axes[1].bar(names,[coverage['class_counts'][n] for n in names]);axes[1].set(ylabel='Total proposals')
    axes[2].step(np.arange(2793),flag.astype(int),where='mid');axes[2].set(xlabel='LiDAR frame index',ylabel='Navigation review flag',yticks=[0,1],yticklabels=['unflagged','review']);axes[2].grid(alpha=.2)
    fig.savefig(report/'coverage_and_navigation.png',dpi=150);plt.close(fig)
    fits=audit['fresh_deskewed_registration']['fit'];held=fits['header_time']['holdout'];free=fits['free_time']['holdout']
    translation=held['planar_translation_error_m'];heading=held['yaw_component_error_deg'];fullangle=held['rotation_error_deg']
    intervals=audit['navigation_status']['position_type_intervals'];start=intervals[0]['start_ns']
    interval_table=''.join(f'<tr><td>{r["label"]}</td><td>{(r["start_ns"]-start)/1e9:.2f}</td><td>{(r["end_ns"]-start)/1e9:.2f}</td><td>{r["samples"]}</td></tr>' for r in intervals)
    stream_table=''.join(f'<tr><td>{name}</td><td>{s["samples"]}</td><td>{s["median_hz"]:.2f}</td><td>{s["interval_ms"]["max"]:.3f}</td><td>{s["nonpositive_steps"]}</td></tr>' for name,s in audit['streams'].items())
    text=f'''# RaDelft annotation_v1

2026-11-20。当前已下载 Scene6，共2793帧；此版本完成全帧LiDAR自动检测和官方里程计质量检查。

## 标注结果

- 全部2793帧均有检测完成记录，索引0–2792；零检测帧{len(coverage['zero_detection_frames'])}，不是缺帧。
- 共{coverage['total_boxes']}个3D候选框；类别统计：{coverage['class_counts']}。
- 模型PV-RCNN / KITTI，保存阈值0.3；v4标定与逐点运动补偿沿用已验证版本。
- 模型输入范围为LiDAR x∈[0,70.4]m、y∈[-40,40]m、z∈[-3,1]m。此版本覆盖全部帧，但检测范围是前方KITTI ROI，并非360°全场景标全；范围外目标仍待后续补充。
- 框为自动待审核候选，存在跨数据集漏检/误检；`track_id`保留null，帧内`id`不是跨帧身份。
- 实际Toolbox项目根目录就是本目录，annotations中的数据是今后继续编辑的主副本。

## 目录

| 路径 | 内容 |
|---|---|
| project.json / annotations/ | 实际Toolbox项目、全部逐帧标注、Scene6_index.json覆盖统计 |
| exports/Scene6/ | 本次冻结的JSONL候选框导出、逐帧计数CSV |
| calibration/Scene6/ | 唯一接受版本v4及配套motion_samples.npz；诊断拟合没有写入此矩阵 |
| odometry/Scene6/official_topics/ | 官方导航、GPS、IMU、TF、相机/LiDAR元数据原样副本 |
| odometry/Scene6/audit/ | 质量结果、对齐采样、逐帧质量标记、重新配准数据与图 |
| code/ | Toolbox、ADDataViewer及官方脚本快照、Git状态/补丁 |
| models/ckpts/ | 已安装模型权重，保持现有可用模型；model_manifest.json说明本次使用的PV-RCNN |
| cache/radelft/ | 逐点补偿后的模型输入缓存、雷达预览缓存 |
| cache/jobs/ / runtime_state/ | 检测任务记录、软件会话状态 |
| reports/ | 检测视频、单帧示例、校准研究历史及本版本汇总 |
| data_index/ | 原始Scene6的相对路径和文件大小/mtime索引 |
| manifests/ | 运行核对、文件校验、版本状态 |

原始数据仍在`../Scene6`，本目录通过相对路径索引引用，没有再次复制相机/点云/RadarCube/RawData。
重要派生数据、标注、导航原始JSON、权重和关键代码已集中在本目录。

## 官方里程计结论

`gps_odom`为`utm -> an_device`平面导航：z、roll、pitch均为0，TF里没有可用rslidar/an_device静态链。
适合作为平面运动先验，不能直接当完整LiDAR6DoF真值。里程计约100Hz且没有倒序/重复或大于30ms的间断。

定位类型92.56%为RTK_INTEGER；约159.65–162.94s为NONE，162.95–180.44s为DIFF_PSEUDORANGE。
按LiDAR采样为2585帧RTK、33帧NONE、175帧差分；前8帧还没有IMU覆盖。
共{audit['quality_review']['frames_flagged']}帧标为导航复核，不代表应自动删除。

重新配准47组经过v4逐点补偿的0.5秒LiDAR对，46组满足公开质量条件；24组拟合比较用姿态/平面杆臂，22组留出。
保留原header时间时，留出平面平移差中位数{translation['median']:.4f}m、P95 {translation['p95']:.4f}m；
yaw分量中位数{heading['median']:.4f}°、P95 {heading['p95']:.4f}°。
完整旋转差P95 {fullangle['p95']:.3f}°主要含官方平面里程计未提供的roll/pitch。
这属于自然场景LiDAR几何一致性，不是相对测量真值的绝对精度。

原始未逐点补偿的扫描ICP速度有约-74ms最佳相关位移，接近扫描平均采样相对header的-64.984ms。
改用header参考的补偿点云后，额外拟合时间偏移约+15ms，但留出误差没有优于不平移时间的结果，未采用。
gps_time_ref与ROS header相差约18.001s是另一个参考域的观测值，不能直接给ROS传感器加18s。

累计ICP与官方轨迹全局刚体对齐后XY差中位数约13.81m、最大31.46m，双方都可能有误差，不能据此把某一方当真值校正另一方。
本轮输出质量诊断和逐帧标记；没有部署新的里程计、时钟或外参修正。

原始JSON有800条协方差、150条yaw角速度以字符串存储；显式转数值后均有限，属于序列化类型差异，不是800条失效。

## 使用与版本约定

打开http://localhost:3400/，当前项目为RaDelft annotation_v1。也可用start_toolbox.ps1从本目录的代码快照启动并打开本项目。
Toolbox时间轴从1开始计数，文件索引从0开始；例如索引610在界面显示611/2793。
`exports/Scene6/lidar_detections.jsonl`为本次自动候选冻结导出，人工编辑后要重新导出，不能把旧导出当最新主副本。
校验清单记录本次初始快照；后续人工标注、UI状态或缓存变化会产生正常差异，建议审核完成再发布下一版本。
'''
    (TARGET/'README.zh-CN.md').write_text(text,encoding='utf-8')
    schema='''# Annotation schema

Live editable records: annotations/<sequence_id>/frames/<zero_based_index>.json.
Frozen automatic export: exports/Scene6/lidar_detections.jsonl, one record per frame including empty detections.

- center xyz: metres, native LiDAR x forward/y left/z up, deskewed to the exact LiDAR header time.
- size xyz: local box length/width/height in metres. yaw: radians around native LiDAR z.
- timestamp_ns: signed int64 Unix nanoseconds; preserve integer precision.
- score: detector confidence; baseline retention threshold0.3.
- detector input ROI: x [0,70.4], y [-40,40], z [-3,1] metres. All-frame coverage is not 360-degree object coverage.
- class_name: Vehicle / Pedestrian / Bicycle, mapped from the KITTI model's three classes.
- id: frame-local detection identifier. It is not a persistent object identity.
- track_id: null until a separate tracking/review stage assigns persistent identities.
- source_stage=detected, review_status=automatic_unreviewed. Detection completion does not mean all scene objects were found or reviewed.

Camera overlay uses the v4 static matrix and the frame's camera-time motion transform.
Full body/IMU/LiDAR SE3 is not certified. The official flat odometry is not substituted as a LiDAR world pose.
'''
    (TARGET/'ANNOTATION_SCHEMA.md').write_text(schema,encoding='utf-8')
    style='body{max-width:1400px;margin:auto;padding:28px;background:#0b1420;color:#dce8f4;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}a{color:#80dbee}h1,h2{color:white}.card{padding:20px;background:#172539;border:1px solid #354b64;border-radius:12px;margin:22px 0}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px 12px;border-bottom:1px solid #354b64;text-align:right}pre{overflow:auto;background:#08101a;padding:18px}.note{color:#ffd18a}'
    odopage=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Scene6 官方里程计质量</title><style>{style}</style><h1>官方里程计：平面先验可用，完整6DoF尚未建立</h1>
<div class="card"><p>官方gps_odom为utm→an_device，z/roll/pitch全部为0。IMU具有非零roll/pitch，但其完整LiDAR静态链在TF中缺失。本轮未把诊断参数写入标定或实际里程计。</p><p>0.5秒LiDAR重新配准的22组留出：XY差中位数<b>{translation['median']*100:.2f}cm</b>，P95<b>{translation['p95']*100:.2f}cm</b>；yaw分量P95<b>{heading['p95']:.3f}°</b>。这是自然特征一致性，未有测量真值。</p></div>
<img src="audit/navigation_overview.png"><h2>定位状态</h2><table><tr><th>类型</th><th>开始秒</th><th>结束秒</th><th>样本数</th></tr>{interval_table}</table><p>nav_status虽然始终READY，但位置类型会降级。按LiDAR帧保留216个复核标记，包括33帧NONE、175帧差分和前8帧IMU尚未覆盖；不据此自动删除数据。</p>
<h2>时间与采样</h2><table><tr><th>数据流</th><th>样本</th><th>中位频率Hz</th><th>最长间隔ms</th><th>非正间隔</th></tr>{stream_table}</table><p>gps_time_ref与header差约18.001s不能当成ROS时钟修正。未补偿原始扫描ICP的-74ms相关位移接近扫描中点相位-64.984ms；不能把扫描参考时间和硬件时钟偏移混为一谈。</p>
<img src="audit/consistency_diagnostics.png"><h2>检查方法与边界</h2><p>固定每6秒抽取一组0.5秒扫描对，共47组。对两端点云分别进行v4逐点补偿，重新作稳健点面ICP；初始化使用已有LiDAR配准链。筛选条件fitness&gt;.7、plane RMS&lt;.18m，46组通过；24组拟合比较用固定方向和平面杆臂，22组留出。该流程仍依赖LiDAR和既有时间模型，不是独立测量系统。</p><p>完整旋转差P95约0.82°，主要含真实roll/pitch变化，而官方里程计已将这些自由度压平。垂直杆臂不可观测，比较中固定为零仅是计算规范，没有导出为物理安装值。</p><p>可拟合的额外时间偏移约+15ms，但留出XY与yaw均没有改善，故未采用。累计ICP和官方轨迹经全局刚体拟合后的水平差中位数13.81m、最大31.46m；不能把这个数叫作真值ATE，也不能据此直接用累计ICP替代官方导航。</p>
<p>800条协方差和150条yaw角速度曾以字符串序列化；转为数值后均有限。原始JSON原样保留，未把字符串等同传感器丢失。</p><p><a href="audit/audit.json">详细数值</a> · <a href="audit/quality_flags_by_lidar.csv">2793帧质量标记CSV</a> · <a href="audit/official_pose_at_lidar.npz">按LiDAR采样的官方平面位姿</a> · <a href="audit/deskewed_icp_pairs.json">所有47组配准与质量</a> · <a href="../../README.zh-CN.md">版本说明</a></p></html>'''
    (TARGET/'odometry/Scene6/index.html').write_text(odopage,encoding='utf-8')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RaDelft annotation_v1</title><style>{style}</style><h1>RaDelft annotation_v1</h1><p>2026-11-20 · 当前已下载Scene6 · 下一步可做相机/LiDAR融合、人工审核及track ID。</p>
<div class="card"><b>全帧检测完成：2793 / 2793</b><p>保存{coverage['total_boxes']}个自动3D候选框；零检测帧{len(coverage['zero_detection_frames'])}。PV-RCNN KITTI，阈值0.3，沿用v4静态标定及逐点运动补偿。track_id保留null。当前为待审核候选，不代表所有物体均已正确标注。模型输入范围x [0,70.4]m、y ±40m、z [-3,1]m，属于前方检测，360°目标尚未覆盖。</p><p><a href="http://localhost:3400/">实际Toolbox</a> · <a href="annotations/Scene6_index.json">覆盖与类别统计</a> · <a href="exports/Scene6/lidar_detections.jsonl">全帧JSONL导出</a> · <a href="README.zh-CN.md">目录与使用说明</a> · <a href="ANNOTATION_SCHEMA.md">标注坐标/字段约定</a></p></div>
<img src="reports/annotation_v1/coverage_and_navigation.png"><div class="card"><h2>官方里程计质量</h2><p>约100Hz，时间连续；为平面utm→an_device导航，z/roll/pitch为零。92.56%定位记录标为RTK_INTEGER，约20.8秒定位降级。22组留出0.5秒LiDAR对的XY一致性P95约{translation['p95']*100:.2f}cm，yaw分量P95约{heading['p95']:.3f}°；不等于绝对精度。</p><p><a href="odometry/Scene6/index.html">里程计完整检查与图</a> · <a href="odometry/Scene6/audit/quality_flags_by_lidar.csv">逐帧导航质量标记</a></p></div>
<div class="card"><h2>代码、模型和标定</h2><p><a href="calibration/Scene6/calibration.json">接受的v4完整参数</a> · <a href="models/model_manifest.json">模型来源/参数</a> · <a href="reports/ADDataViewer/calibration/radelft_scene6_camera_lidar_v4/index.html">校准研究报告</a> · <a href="reports/Toolbox/radelft_scene6_v4/continuous_0580_0679/index.html">100连续帧视频/滑块</a> · <a href="code/RadarAnnotationToolkit/scripts/audit_radelft_odometry.py">本次检查代码</a></p><p>本目录本身是实际Toolbox项目；后续修改写入annotations。模型、缓存、关键代码和导航原始JSON集中管理。原始Scene6通过../Scene6相对路径索引引用，未复制庞大的原始传感器数据。</p></div>
<p><a href="manifests/runtime_verification.json">实际软件路径核对</a> · <a href="manifests/initial_sha256.json">初始文件校验清单</a> · <a href="data_index/sources.json">原始数据引用</a></p><p class="note">轨迹检查仍没有测量真值；本轮没有部署新的里程计或外参。人工审核后的标注与跟踪结果应形成后续版本。</p></html>'''
    (TARGET/'index.html').write_text(page,encoding='utf-8')
    starter='''$annotationBundle = $PSScriptRoot
$env:RADELFT_DATASET_ROOT = Split-Path -Parent $annotationBundle
$env:RADELFT_ANNOTATION_ROOT = $annotationBundle
$env:TOOLBOX_STATE_ROOT = Join-Path $annotationBundle 'runtime_state'
$env:WORKER_CKPT_ROOT = Join-Path $annotationBundle 'models/ckpts'
Push-Location (Join-Path $annotationBundle 'code/RadarAnnotationToolkit')
try {
    docker compose up -d
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try { Invoke-RestMethod http://127.0.0.1:8000/health | Out-Null; break } catch { Start-Sleep -Seconds 1 }
    }
    Invoke-RestMethod -Method Post http://127.0.0.1:8000/projects/open -ContentType application/json -Body '{"root_path":"/annotation-v1"}' | Out-Null
    Write-Output 'RaDelft annotation_v1 is ready at http://localhost:3400/'
} finally { Pop-Location }
'''
    (TARGET/'start_toolbox.ps1').write_text(starter,encoding='utf-8-sig')
    # Render a contact sheet with the same geometry as the consecutive review.
    sys_path=str(ROOT/'scripts')
    import sys
    sys.path.insert(0,sys_path);sys.path.insert(0,str(ROOT/'services/api'))
    from radelft_v4_sequence import overlay
    from app.adapters.radelft_alignment import RaDelftAlignment,timestamp_ns
    ros=Path('D:/Datasets/RaDelft/Scene6/rosDS');lidar=sorted((ros/'rslidar_points').glob('*.npy'));cameras=sorted((ros/'ueye_left_image_rect_color').glob('*.jpg'))
    times=np.array([timestamp_ns(p) for p in cameras],dtype=np.int64);alignment=RaDelftAlignment(TARGET/'calibration/Scene6/calibration.json',lidar,ros)
    samples=[0,200,400,610,800,1000,1200,1400,1600,1700,1800,2000,2200,2400,2600,2792]
    sheet=Image.new('RGB',(1936,1360),(11,18,28));font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
    P=np.column_stack([alignment.K,np.zeros(3)])
    for number,i in enumerate(samples):
        t=int(alignment.timestamps[i]);ci=int(np.argmin(abs(times-t)));raw=Image.open(cameras[ci]).convert('RGB');boxes=load(TARGET/'annotations'/coverage['sequence_id']/'frames'/f'{i:06d}.json')['annotations']
        image,_,visible=overlay(raw,boxes,alignment.camera_transform(i,int(times[ci])),P,font);x=(number%4)*484;y=(number//4)*340
        sheet.paste(image.resize((484,304)),(x,y+36));ImageDraw.Draw(sheet).text((x+8,y+6),f'{i} | boxes {len(boxes)} | in image {visible}',font=small,fill='white')
    sheet.save(report/'sample_frames.jpg',quality=94)
    page=(TARGET/'index.html').read_text(encoding='utf-8').replace('<div class="card"><h2>官方里程计质量</h2>','<img src="reports/annotation_v1/sample_frames.jpg"><div class="card"><h2>官方里程计质量</h2>')
    (TARGET/'index.html').write_text(page,encoding='utf-8')
    (TARGET/'WORK_IN_PROGRESS.txt').unlink(missing_ok=True)
    print('Built central report, navigation report, contact sheet and launcher',flush=True)


if __name__=='__main__':main()
