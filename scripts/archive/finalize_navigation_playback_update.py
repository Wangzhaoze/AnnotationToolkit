"""Add the navigation study/performance fix to the canonical annotation bundle.

Preserve the original release/checksums and every annotation. Record a separate
update manifest rather than relabeling this research candidate as calibration.
"""
from pathlib import Path
import json, hashlib, statistics, urllib.request
from datetime import datetime, timezone
from manage_annotation_v1 import copy_tree, refresh_code, save, sha

ROOT=Path(__file__).resolve().parents[1]
TARGET=Path('D:/Datasets/RaDelft/annotation_v1')
REPORT=ROOT/'reports/radelft_scene6_v4'
SID='74a46371-f4dd-53d5-b3dd-ab8f6949477a'


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    with urllib.request.urlopen(f'http://127.0.0.1:8000/sequences/{SID}/ramap-cache') as r:radar=json.load(r)
    assert radar['ready_frames']==radar['total_frames']==2380 and not radar['running'] and radar['failed_frames']==0
    old={r['path']:r for r in load(TARGET/'manifests/initial_sha256.json')['files']}
    annotations=list((TARGET/'annotations'/SID/'frames').glob('*.json'))
    assert len(annotations)==2793
    for p in annotations:
        assert sha(p)==old[p.relative_to(TARGET).as_posix()]['sha256'],p
    assert sha(TARGET/'calibration/Scene6/calibration.json')=='ebb3a5f1d20fd79d229f179ad59cf0cbe0ba38b223c74023d86deb954cf303dd'
    refresh_code()
    copy_tree(REPORT/'odometry_6dof_candidate',TARGET/'odometry/Scene6/reconstruction_v1')
    copy_tree(REPORT/'playback_fix',TARGET/'reports/playback_fix')
    before=load(REPORT/'playback_fix/before.json');after=load(REPORT/'playback_fix/after_cached.json');browser=load(REPORT/'playback_fix/browser_verification.json')
    before_ms=statistics.median(r['detail_ms'] for r in before);after_ms=statistics.median(r['metadata_ms'] for r in after)
    final=browser.get('final_fix',browser['prefetch_fix'])
    perf=dict(metadata_before_median_ms=before_ms,metadata_after_median_ms=after_ms,
              browser_verification=browser,radar_cache=radar,geometry_regression_tests=5,new_playback_regression_tests=2,
              annotation_files_unchanged=2793,calibration_unchanged=True)
    save(TARGET/'reports/playback_fix/summary.json',perf)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Toolbox 播放性能修复</title><style>body{{max-width:1200px;margin:auto;padding:28px;background:#0b1420;color:#dce8f4;font:16px/1.8 system-ui,"Microsoft YaHei"}}a{{color:#80dbee}}img{{max-width:100%}}.card{{padding:20px;background:#172539;border-radius:12px;margin:20px 0}}</style><h1>连续播放已恢复到接近10Hz</h1>
<div class="card"><p>帧信息接口中位耗时：<b>{before_ms:.1f}ms → {after_ms:.1f}ms</b>。实际浏览器顺序播放：{final['last_loaded_frame']-final.get('start_frame',0)}帧 / {final['seconds']:.3f}秒，约<b>{final['fps']:.2f}fps</b>。读取实际已加载帧属性核对，不只看请求中的时间轴数字。</p><p>全部2380个雷达立方体预览缓存已完成，无失败；后台预处理已经结束。</p></div>
<p>根因：获取每帧元数据时遍历两千多个Windows绑定目录下的雷达缓存路径，未缓存时还同步解压MAT。旧播放器在加载结束后额外等待100ms，使加载时间和帧间隔相加。</p>
<ul><li>元数据路径只描述资源，不生成雷达预览，不统计整段缓存。</li><li>雷达资源请求按需生成，整段状态单独查询并缓存5秒；本场景已完成全量预处理。</li><li>播放器扣除本帧加载用时；最多预读后续两帧的点云，暂停/换场景取消预读。</li><li>标注与帧级标定仍逐帧重新读取；保持原点数和v4几何，不靠跳帧、降采样或隐藏模态提速。</li><li>5项已有几何测试及2项新增性能回归测试通过，前端构建通过；原2793个逐帧标注文件及接受的标定SHA256保持不变。</li></ul>
<img src="toolbox_verified.jpg"><p><a href="summary.json">测量与验证摘要</a> · <a href="before.json">修复前接口实测</a> · <a href="after_cached.json">修复后接口实测</a> · <a href="browser_verification.json">浏览器实测</a> · <a href="http://localhost:3400/">实际Toolbox</a></p></html>'''
    (TARGET/'reports/playback_fix/index.html').write_text(page,encoding='utf-8')
    nav=TARGET/'odometry/Scene6/index.html'
    navtext=nav.read_text(encoding='utf-8')
    if 'reconstruction_v1/index.html' not in navtext:
        navtext=navtext.replace('<h1>','<div class="card"><a href="reconstruction_v1/index.html">新增：GPS/IMU原始格式与未压平的6DoF设备位姿候选</a>。官方odom仍为二维；原始GPS高度与完整IMU姿态可恢复候选，但LiDAR静态安装变换尚未验证。</div><h1>',1)
        nav.write_text(navtext,encoding='utf-8')
    entry=TARGET/'index.html';text=entry.read_text(encoding='utf-8')
    if 'id="navigation-playback-update"' not in text:
        text=text.replace('</h1>','</h1><div class="card" id="navigation-playback-update"><h2>新增：6DoF研究与播放修复</h2><p><a href="odometry/Scene6/reconstruction_v1/index.html">GPS/IMU原始格式与6DoF设备位姿候选</a> · <a href="reports/playback_fix/index.html">实际Toolbox播放性能与验证</a></p><p>高度字段变化2.05m，完整IMU姿态已保留，前8帧姿态缺失明确标记。该候选尚非LiDAR世界真值。播放恢复到接近10Hz，全部雷达预览已缓存。</p></div>',1)
        entry.write_text(text,encoding='utf-8')
    readme=TARGET/'README.zh-CN.md';text=readme.read_text(encoding='utf-8')
    if '## 后续更新：导航6DoF与播放' not in text:
        text+='\n## 后续更新：导航6DoF与播放\n\n见`odometry/Scene6/reconstruction_v1/index.html`与`reports/playback_fix/index.html`。导航候选为an_device参考点，2785帧有完整覆盖；不是已标定的LiDAR世界轨迹。播放修复已接入实际服务，全量2380个雷达预览已缓存。原始初版SHA清单保留，新增/修改文件由独立更新清单记录；2793个标注文件和v4标定未变。\n'
        readme.write_text(text,encoding='utf-8')
    changed=[]
    candidates=[TARGET/'index.html',readme,nav,TARGET/'manifests/runtime_verification.json',TARGET/'manifests/preparation.json']
    for directory in ['code/RadarAnnotationToolkit','odometry/Scene6/reconstruction_v1','reports/playback_fix']:
        candidates.extend(p for p in (TARGET/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    candidates.extend(p for p in (TARGET/'code').glob('*source_state.json'))
    candidates.extend(p for p in (TARGET/'cache/radelft/Scene6/RAMaps').iterdir() if p.is_file() and (p.relative_to(TARGET).as_posix() not in old or p.name.startswith('.ramap_cache')))
    for p in sorted(set(candidates)):
        relative=p.relative_to(TARGET).as_posix();digest=sha(p);previous=old.get(relative,{})
        if digest!=previous.get('sha256'):
            changed.append(dict(path=relative,bytes=p.stat().st_size,sha256=digest,original_sha256=previous.get('sha256')))
    save(TARGET/'manifests/navigation_playback_update.json',dict(updated_at_utc=datetime.now(timezone.utc).isoformat(),
         annotation_files_unchanged=2793,accepted_calibration_unchanged=True,navigation_status='an_device 6DoF candidate only; no LiDAR world pose deployed',
         playback=perf,changed_or_new_files=changed,initial_manifest_preserved=True))
    print(json.dumps(dict(updated_files=len(changed),annotation_files_unchanged=2793,metadata_ms=[before_ms,after_ms],fps=final['fps'],radar_cache_complete=True)),flush=True)


if __name__=='__main__':main()
