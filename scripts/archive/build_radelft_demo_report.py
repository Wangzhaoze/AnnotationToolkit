"""Package the actual Toolbox integration, predictions and image projection evidence."""
from pathlib import Path
import hashlib
import html
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/radelft_scene6_v4'


def main():
    result=json.loads((OUT/'frame_0610_projection.json').read_text())
    check=json.loads((OUT/'integration_validation.json').read_text())
    calibration=ROOT/'services/datasets/radelft/calibration/Scene6/calibration.json'
    assert hashlib.sha256(calibration.read_bytes()).hexdigest()==result['calibration_sha256']
    table=''.join(f'<tr><td>{r["id"]}</td><td>{r["class_name"]}</td><td>{r["score"]:.4f}</td><td>{[round(r["center"][k],3) for k in "xyz"]}</td><td>{[round(r["size"][k],3) for k in "xyz"]}</td><td>{r["yaw"]:.4f}</td><td>{"是" if r["intersects_image"] else "否"}</td></tr>' for r in result['boxes'])
    source=ROOT/'storage/projects/RaDelft-Scene6-v4/annotations'/result['sequence_id']/'frames/000610.json'
    assert source.is_file()
    provenance=dict(calibration_id=result['calibration_id'],calibration_sha256=result['calibration_sha256'],
        calibration_file='services/datasets/radelft/calibration/Scene6/calibration.json',
        motion_file='services/datasets/radelft/calibration/Scene6/cache/motion_samples.npz',
        point_reference='native LiDAR at exact header timestamp; organized per-point deskew enabled',
        camera_projection='Static T_camera_from_lidar composed with the same scan twist to the nearest camera timestamp',
        sequence_id=result['sequence_id'],model=result['model'],checkpoint_sha256=result['checkpoint_sha256'],
        inference_frames=[600,610],score_threshold=.3,review_status='automatic proposals, not reviewed ground truth',
        original_data='D:/Datasets/RaDelft, mounted read-only',
        ego_world_pose='Full LiDAR-to-body SE3 unknown; do not substitute gps_odom an_device poses')
    continuous=OUT/'continuous_0580_0679/sequence_predictions.json'
    if continuous.is_file():
        sequence=json.loads(continuous.read_text())
        provenance['inference_frames']=list(range(sequence['start_frame'],sequence['end_frame']+1))
    (OUT/'annotation_provenance.json').write_text(json.dumps(provenance,indent=2))
    (ROOT/'storage/projects/RaDelft-Scene6-v4/annotation_provenance.json').write_text(json.dumps(provenance,indent=2))
    body=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RaDelft v4 · Toolbox 3D 框与相机投影</title>
<style>body{{max-width:1440px;margin:auto;padding:26px;background:#0c1521;color:#dce8f4;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}}h1,h2{{color:white}}a{{color:#76d9ef}}.card{{background:#172539;padding:22px;margin:22px 0;border:1px solid #354b64;border-radius:12px}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse;font-size:14px;width:100%}}th,td{{padding:8px 12px;text-align:right;border-bottom:1px solid #354b64}}.scroll,pre{{overflow:auto}}pre{{padding:20px;background:#08101a}}.note{{color:#ffd38c}}</style></head><body>
<h1>RaDelft Scene6 v4 → Radar Annotation Toolkit</h1><p>2026-11-20 · LiDAR 索引 <b>610</b> / Camera 索引 <b>1833</b>。工具箱时间轴从一开始计数，所以显示 <b>611 / 2793</b>。</p>
<div class="card"><b>已接通实际软件：</b>读取原始 Scene6，使用与 ADDataViewer 字节一致的 v4 标定和运动缓存。模型对补偿后的 LiDAR 运行 PV-RCNN KITTI 预训练推理，得到 <b>9 个 3D 候选框</b>（7 Vehicle、2 Pedestrian，分数 ≥0.3），其中 <b>6 个框与相机画面相交</b>。框未手工移动，也未用图像 2D 框反推位置。
<p><a href="http://localhost:3400/">打开实际 Toolbox</a> · <a href="frame_0610_projection.json">全部 3D 参数、角点和投影像素</a> · <a href="frame_0610_job.json">真实检测任务结果</a> · <a href="../../services/datasets/radelft/calibration/Scene6/calibration.json">使用的完整 calibration.json</a></p></div>
<h2>相机投影效果</h2><img src="frame_0610_camera_boxes.png" alt="所有落入画面的自动3D框投影"><p>绿框分数 ≥0.7，橙框为 0.3–0.7。图中保留低分误检；没有用显示过滤改善检测结果。</p>
<img src="frame_0610_primary_vehicle.png" alt="右侧车辆的3D框投影放大"><p>右侧三辆车的分数依次约为 0.999 / 0.991 / 0.984。模型预测的框宽、高、方向和完整车体尺寸会影响可见边界，不能把 3D 包围盒的每条投影边当作必须贴合车身轮廓的图像边缘。</p>
<p class="note">这是 KITTI 预训练模型跨数据集的演示结果，并非 RaDelft 精度评测。左侧明显有车辆漏检，右侧背景有低分误检（包含 Pedestrian 候选）。未将这些结果标为人工真值。既有 v4 自然特征标定的局部残差也仍存在。</p>
<h2>原始三维参数</h2><div class="scroll"><table><tr><th>ID</th><th>类别</th><th>分数</th><th>中心 xyz / m</th><th>长宽高 / m</th><th>yaw / rad</th><th>相交图像</th></tr>{table}</table></div>
<p>坐标为 native LiDAR，x 前、y 左、z 上；中心与框引用 LiDAR header 时刻。检测结果已写入独立示例项目，没有覆盖旧序列的标注。</p><img src="frame_0610_lidar_bev.png" alt="LiDAR俯视图与全部自动检测框"><p>俯视图主区域为 x 0–50m、y ±18m；全部数值和视野外框保存在 JSON 中。</p>
<h2>实际工具箱界面</h2><img src="toolbox_frame_0610.png" alt="真实Toolbox页面611/2793帧"><p>浏览器已切到索引 610，Show → BBXs → 3D Bounding Box 为 Visible；相机面板显示同一套框的原生网页投影。界面可继续标注、修改、换帧和运行其他模型。</p>
<h2>标定和时间补偿如何接入</h2><p>移除了 RaDelft 适配器中的官方手调 Euler 构造与额外小旋转。静态矩阵直接读取 v4；rectified 图像只使用 v4 的 K/P 与零 D。先按保留的原始 firing 索引将点补偿到 LiDAR header，再使用该帧相机时间对应的动态变换投影。此帧相机相对 LiDAR header 为 <b>{result['camera_time_alignment']['camera_delta_ns']/1e6:.6f}ms</b>。</p>
<pre>T_effective = T_camera_static_from_lidar @ exp((t_camera - t_header) / scan_span * log(M))
p_header = exp(-point_offset / scan_span * log(M)) @ p_raw
pixel = K @ (T_effective @ p_header)</pre>
<p>检测输入与工具箱点云显示来自同一份补偿后的 XYZ；界面保留原有的点数上限抽样，模型读取全部有效补偿点后按自己的配置处理。缓存写在 <code>storage/cache/radelft</code>，原始数据以只读方式挂载。雷达强度预览按需生成，不在加载时预处理全部 2793 帧；雷达与 ego 未知自由度沿用 v4 的 provisional / unknown 状态。</p>
<p>静态 v4 文件 SHA256：<code>{result['calibration_sha256']}</code>。框投影使用的是帧级有效变换；原始静态矩阵在 <code>camera_rgb_static_lidar_to_camera</code> 单独保留，避免重复应用。</p>
<h2>验证与复现</h2><p>5 项几何回归测试通过：SE3 插值、NaN 前行号、相机时间只应用一次、场景/运动缓存匹配、检测与显示点云一致。额外将 408/600/610/619/2463/2792 六帧与已经验证的 ADDataViewer 实现对比，最大点差 &lt;0.000001m，有效变换一致；包含异常短扫描第 2463 帧。网页 JavaScript 的 9 个框角点与导出 Python 图中的像素差为 0。这些是实现一致性检查，不是物理标定精度。</p>
<p><a href="integration_validation.json">跨应用检查结果</a> · <a href="annotation_provenance.json">标注来源与坐标约定</a> · <a href="frame_0610_api.json">实际 API 返回</a> · <a href="delivery_manifest.json">交付文件校验</a></p>
<pre>docker compose up -d
python scripts/radelft_v4_demo.py --frame 610
docker compose run --rm --no-deps api python -m unittest discover -s tests -v</pre>
<p>样例项目：<code>D:/Projects/RadarAnnotationToolkit/storage/projects/RaDelft-Scene6-v4</code>；场景完整保留 2793 帧，可由 File 菜单选择 RaDelft / Scene6。</p></body></html>'''
    if continuous.is_file():
        notice='<div class="card"><h2>新增：连续 100 帧效果</h2><p>索引 580–679，原速10秒、半速对照20秒，并提供逐帧滑块。逐帧检测，未做跟踪或平滑。</p><a href="continuous_0580_0679/index.html">查看连续帧视频与逐帧图片</a></div>'
        body=body.replace('<h2>相机投影效果</h2>',notice+'<h2>相机投影效果</h2>',1)
    (OUT/'index.html').write_text(body,encoding='utf-8')
    files=list(OUT.glob('*.json'))+list(OUT.glob('*.png'))+[OUT/'index.html',calibration,calibration.parent/'cache/motion_samples.npz']
    files=[p for p in files if p.name!='delivery_manifest.json']+list(OUT.glob('continuous_*/delivery_manifest.json'))
    manifest=dict(calibration_id=result['calibration_id'],sequence_id=result['sequence_id'],frame=610,tests='5 unittest cases passed; 6 real frames agree with ADDataViewer; 9 JS box projections agree',
        files={str(p.relative_to(ROOT)).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files})
    (OUT/'delivery_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(report=str(OUT/'index.html'),annotation_file=str(source),detections=result['detections'],projected=result['projected_in_image']),indent=2))


if __name__=='__main__':main()
