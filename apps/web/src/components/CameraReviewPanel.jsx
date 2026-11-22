import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { API_BASE, request } from "../lib/api";

const CATEGORIES={problem:"严重问题候选",supported:"相机支持较强",uncertain:"存疑 / 不可判",all:"全部"};
const TYPES={camera_supported:"相机与点云吻合",class_mismatch:"类别不一致",cross_family_semantic_conflict:"语义类别冲突",oversized_box:"框可能偏大",undersized_box:"框可能偏小",box_mask_misalignment:"框与实例错位",ground_like_false_positive:"地面状误检候选",missing_3d_candidate:"漏检3D框候选",manual_box_added:"人工补框，待复检",unobservable:"不具备可靠观察条件",inconclusive:"证据不足"};
const REASONS={outside_good_camera_fov:"框不完整处于可靠相机视野内",range_not_reliable:"距离超出审核范围",near_plane_or_behind_camera:"过近、跨相机平面或位于相机后方",image_target_too_small:"图像目标太小",insufficient_visible_lidar_points:"可见点云不足",likely_occluded_or_depth_sparse:"可能遮挡或深度证据稀疏",camera_no_matching_instance:"没有匹配相机实例；不能据此证明误检",camera_geometry_or_class_evidence_inconclusive:"几何或类别证据仍不充分",strong_same_class_mask_and_lidar_agreement:"同类实例掩膜与可见点云一致",strong_camera_instance_with_lidar_depth_but_no_3d_box_coverage:"高置信相机实例有LiDAR深度，但已有3D框未覆盖",missing_candidate_not_temporally_confirmed:"漏检候选尚未连续确认"};
const pct=x=>x==null?"—":`${(x*100).toFixed(1)}%`;
const labelClass=x=>x==="pedestrian"?"person":x;

export default function CameraReviewPanel({currentSequenceId,frameIndex=0,totalFrames=0,onReviewFocus,onReviewChange,onReviewManual}) {
  const [status,setStatus]=useState(null),[category,setCategory]=useState("problem"),[decision,setDecision]=useState("pending"),[track,setTrack]=useState(""),[type,setType]=useState("all"),[offset,setOffset]=useState(0);
  const [items,setItems]=useState([]),[total,setTotal]=useState(0),[tracks,setTracks]=useState([]),[selected,setSelected]=useState(null),[error,setError]=useState(""),[busy,setBusy]=useState(false),[revision,setRevision]=useState(0);
  const [large,setLarge]=useState(false),[confirm,setConfirm]=useState(null),[editing,setEditing]=useState(false),[form,setForm]=useState(null),[propagate,setPropagate]=useState(false),[history,setHistory]=useState([]);
  const [crop,setCrop]=useState(true),[overlay,setOverlay]=useState(true);
  const [segmentation,setSegmentation]=useState(false);
  const [frameFilter,setFrameFilter]=useState("");
  const root=currentSequenceId?`/sequences/${currentSequenceId}/camera-review`:null;
  useEffect(()=>{setSelected(null);setOffset(0);},[currentSequenceId]);
  useEffect(()=>{
    if(!root)return undefined;let live=true,timer;
    async function poll(){try{const s=await request(root+"/status");if(live)setStatus(s);}catch(e){if(live)setError(e.message);}finally{if(live)timer=setTimeout(poll,3000);}}
    poll();return()=>{live=false;clearTimeout(timer);};
  },[root,revision]);
  useEffect(()=>{
    if(!root||!status?.available)return undefined;let live=true;
    const params=new URLSearchParams({category,status:decision,offset:String(offset),limit:"24"});if(track.trim())params.set("track_id",track.trim());if(type!=="all")params.set("issue_type",type);if(Number.isInteger(Number(frameFilter))&&Number(frameFilter)>0)params.set("frame",String(Number(frameFilter)-1));
    Promise.all([request(root+"/issues?"+params),request(root+"/tracks?limit=80&search="+encodeURIComponent(track)),request(root+"/history")]).then(([rows,ts,hs])=>{if(live){setItems(rows.items);setTotal(rows.total);setTracks(ts);setHistory(hs);setError("");}}).catch(e=>{if(live)setError(e.message);});
    return()=>{live=false;};
  },[root,category,decision,track,type,frameFilter,offset,revision,status?.available,status?.actions_enabled]);

  async function select(row){setBusy(true);try{const issue=await request(root+"/issues/"+row.id);setSelected(issue);setEditing(false);setConfirm(null);onReviewFocus?.(issue);}catch(e){setError(e.message);}finally{setBusy(false);}}
  function edit(){const b=selected.annotation||selected.candidate_box;if(!b)return;setForm({class_name:labelClass(b.class_name),x:b.center.x,y:b.center.y,z:b.center.z,l:b.size.x,w:b.size.y,h:b.size.z,yaw:(b.yaw||0)*180/Math.PI,roll:(b.roll||0)*180/Math.PI,pitch:(b.pitch||0)*180/Math.PI,track_id:selected.track_id||""});setPropagate(false);setEditing(true);}
  function formBox(){return {class_name:form.class_name,center:{x:Number(form.x),y:Number(form.y),z:Number(form.z)},size:{x:Number(form.l),y:Number(form.w),z:Number(form.h)},yaw:Number(form.yaw)*Math.PI/180,roll:Number(form.roll)*Math.PI/180,pitch:Number(form.pitch)*Math.PI/180};}
  async function action(payload){setBusy(true);setError("");try{const result=await request(root+"/issues/"+selected.id+"/decision",{method:"POST",body:JSON.stringify(payload)});await onReviewChange?.(result,selected);setSelected(null);setConfirm(null);setLarge(false);setEditing(false);setRevision(x=>x+1);}catch(e){setError(e.message);}finally{setBusy(false);}}
  async function undo(a){setBusy(true);try{await request(root+"/actions/"+a.id+"/undo",{method:"POST",body:JSON.stringify({confirmed:true})});await onReviewChange?.({},selected);setConfirm(null);setRevision(x=>x+1);}catch(e){setError(e.message);}finally{setBusy(false);}}
  async function recheck(){setBusy(true);try{const a=await request(root+"/issues/"+selected.id+"/recheck",{method:"POST"});setSelected(a);setRevision(x=>x+1);}catch(e){setError(e.message);}finally{setBusy(false);}}
  async function manualEdit(){setBusy(true);try{await request(root+"/prepare-edit",{method:"POST"});await onReviewManual?.(selected);}catch(e){setError(e.message);}finally{setBusy(false);}}
  async function inspectNeighbor(n){setBusy(true);try{const r=await request(root+"/issues?category=all&status=all&track_id="+encodeURIComponent(n.track_id)+"&frame="+selected.frame_index);const item=r.items.find(x=>x.annotation_id===n.annotation_id);if(item)await select(item);else setError("该相邻框的审核记录尚未准备好。");}catch(e){setError(e.message);}finally{setBusy(false);}}
  const metrics=selected?.metrics||{};const available=status?.actions_enabled&&!busy;const actual=Boolean(selected?.annotation_id);const progress=status?.segmentation;const analysis=status?.analysis;
  const evidence=selected?`${API_BASE}${root}/issues/${selected.id}/evidence?revision=${revision}`:null;
  const detail=selected?<>
    <div className={`review-category ${selected.category}`}>{CATEGORIES[selected.category]} · {selected.track_id||selected.candidate_group_id||"相机漏检候选"}</div>
    <p>第 {selected.toolbox_frame??selected.frame_index+1} 帧 · {selected.class_name} · {(selected.issue_types||[]).map(t=>TYPES[t]||t).join(" / ")}</p>
    <div className="review-metrics">
      <span>盒内可见点落在实例掩膜</span><strong>{pct(metrics.point_in_instance_mask_ratio)}</strong>
      <span>实例深度点被3D框覆盖</span><strong>{pct(metrics.mask_point_coverage)}</strong>
      <span>盒内点落在实例2D框</span><strong>{pct(metrics.point_in_instance_bbox_ratio)}</strong>
      <span>可见点 / 框内点</span><strong>{metrics.visible_nonground_points??metrics.instance_lidar_points??"—"} / {metrics.points_in_3dbox??"—"}</strong>
      <span>距离</span><strong>{metrics.distance_m?.toFixed(1)??"—"} m</strong>
      <span>相机实例分数</span><strong>{(metrics.score??metrics.camera_score)?.toFixed(3)??"—"}</strong>
      <span>相机实例类别</span><strong>{metrics.class_name||selected.matched_instance?.class_name||"—"}</strong>
      {!actual?<><span>现有框最高覆盖率</span><strong>{pct(metrics.max_existing_box_coverage)}</strong><span>候选连续命中帧数</span><strong>{selected.candidate_group_hits??"汇总中"}</strong></>:null}
    </div>
    <ul className="review-reasons">{(selected.reasons||[]).map(r=><li key={r}>{REASONS[r]||r}</li>)}</ul>
    {metrics.rider_instance_id?<p className="panel-hint">两轮车审核联合了位置、深度一致的骑行人掩膜；单独的 bicycle 掩膜不代表完整骑行目标范围。</p>:null}
    {selected.stale?<p className="review-warning">框在分析后已修改。请重新检查，避免使用旧证据。</p>:null}
    {!actual?<p className="review-warning">3D预览仅为当前可见点簇初值，尚未保存；遮挡方向的尺寸与朝向需人工调整。</p>:null}
    {!actual&&selected.nearby_tracks?.length?<details><summary>附近轨迹：可检查是否为已有框错位</summary>{selected.nearby_tracks.map(n=><button className="review-track" key={n.annotation_id} disabled={busy} onClick={()=>inspectNeighbor(n)}>{n.track_id||n.annotation_id} · {n.distance_m.toFixed(1)} m · 检查现有框</button>)}</details>:null}
    <div className="review-actions">
      <button disabled={!available||selected.stale} onClick={()=>action({action:"accept"})}>{actual?"人工认可当前框":"确认为漏检（待补框）"}</button>
      <button disabled={!available} onClick={()=>action({action:"ignore",note:"用户暂时忽略"})}>暂时忽略</button>
      <button disabled={!available} onClick={edit}>{actual?"矫正框 / 类别":"补建3D框"}</button>
      {actual?<button disabled={!available||selected.stale} onClick={()=>setConfirm({action:"delete_box",text:`删除第${selected.frame_index+1}帧的当前框 ${selected.annotation_id}？原记录会保留，可撤销。`})}>删除当前误检框</button>:null}
      {selected.track_id?<button disabled={!available||selected.stale} onClick={()=>setConfirm({action:"delete_track",scope:"track",text:`删除整条轨迹 ${selected.track_id} 的 ${selected.track_box_count??"全部"} 个框？将检查所有帧是否已修改，原记录保留，可撤销。`})}>删除整轨误检</button>:null}
      {selected.track_id?<button disabled={!available} onClick={()=>setConfirm({action:"ignore",scope:"track",text:`将整条轨迹 ${selected.track_id} 的 ${selected.track_box_count??"全部"} 条逐帧审核暂时忽略？不改动3D框，可撤销。`})}>暂时忽略整轨</button>:null}
      {actual?<button disabled={busy} onClick={recheck}>重新检查当前框</button>:null}
      {actual?<button disabled={!available} onClick={manualEdit}>在3D视图中调整</button>:null}
    </div>
    {editing&&form?<div className="review-editor">
      <label>类别<select aria-label="Review correction class" value={form.class_name} onChange={e=>setForm({...form,class_name:e.target.value})}>{(status?.classes||[]).map(c=><option key={c}>{c}</option>)}</select></label>
      {[['x','中心X / m'],['y','中心Y / m'],['z','中心Z / m'],['l','尺寸X / m'],['w','尺寸Y / m'],['h','尺寸Z / m'],['yaw','yaw / °'],['roll','roll / °'],['pitch','pitch / °']].map(([key,label])=><label key={key}>{label}<input aria-label={'Review '+label} type="number" step="0.01" value={form[key]} onChange={e=>setForm({...form,[key]:e.target.value})}/></label>)}
      {!actual?<label>Track ID（留空新建人工ID）<input value={form.track_id} onChange={e=>setForm({...form,track_id:e.target.value})}/></label>:null}
      {actual&&selected.track_id?<label><input type="checkbox" checked={propagate} onChange={e=>setPropagate(e.target.checked)}/>同步整条轨迹尺寸与类别</label>:null}
      <button disabled={!available} onClick={()=>setConfirm({action:actual?"correct_box":"add_box",box:formBox(),propagate_size:propagate,track_id:form.track_id||null,text:propagate?`把尺寸与类别同步到整条轨迹 ${selected.track_id}，并修改当前帧位置/朝向？`:`保存第${selected.frame_index+1}帧人工框：${form.class_name}，中心(${form.x}, ${form.y}, ${form.z})，尺寸(${form.l}, ${form.w}, ${form.h})？`})}>确认前预览修改</button>
      <button onClick={()=>setEditing(false)}>取消编辑</button>
    </div>:null}
  </>:null;

  return <section className="camera-review-panel">
    <h3>相机辅助审核</h3>
    {!root?<p>请先加载数据集。</p>:null}
    {status?.available?<>
      <p className="panel-hint">七类实例分割 {progress?.frames_done||0}/{progress?.frames_total||0} · 审核 {analysis?.frames_done||0}/{analysis?.frames_total||0}</p>
      <button onClick={()=>setSegmentation(true)}>查看本帧七类实例分割</button>
      {!status.actions_enabled?<p className="review-warning">全帧分析仍在进行，可浏览已完成证据；完成后开放标注处置。</p>:null}
      <div className="review-counts">{["problem","supported","uncertain"].map(c=><button key={c} className={category===c?"active-toggle":""} onClick={()=>{setCategory(c);setOffset(0);}}>{CATEGORIES[c]}<b>{status.counts?.[c]||0}</b></button>)}</div>
      <details><summary>指标与可靠观察条件</summary><p>只在完整相机FOV内、{status.limits?.max_review_distance_m}m以内、至少{status.limits?.min_visible_points}个可见点时作强判断。绿色掩膜与青色点表示吻合，红点在掩膜外；黄色线是3D框。点占比不是准确率。相机未检出本身不证明误检。</p></details>
      <label>审核状态<select value={decision} onChange={e=>{setDecision(e.target.value);setOffset(0);}}><option value="pending">待处理</option><option value="accepted">人工认可</option><option value="ignored">暂时忽略</option><option value="resolved">已处置</option><option value="all">全部</option></select></label>
      <label>问题类别<select value={type} onChange={e=>{setType(e.target.value);setOffset(0);}}><option value="all">全部问题类型</option>{Object.entries(TYPES).map(([v,t])=><option key={v} value={v}>{t}</option>)}</select></label>
      <label>Track ID<input aria-label="Review track filter" placeholder="P3- / N3C- / N3M-" value={track} onChange={e=>{setTrack(e.target.value);setOffset(0);}}/></label>
      <label>审核帧号（从1开始）<input aria-label="Review frame filter" type="number" min="1" max={totalFrames} placeholder="全部帧" value={frameFilter} onChange={e=>{setFrameFilter(e.target.value);setOffset(0);}}/></label>
      <div className="button-row"><button onClick={()=>{setFrameFilter(String(frameIndex+1));setCategory('all');setTrack('');setType('all');setDecision('all');setOffset(0);}}>仅看当前帧</button><button onClick={()=>{setCategory('all');setTrack('');setType('all');setFrameFilter('');setOffset(0);}}>全部结果</button><button onClick={()=>setRevision(x=>x+1)}>刷新</button></div>
      <p>{total} 条 · 当前 {Math.min(offset+1,total)}–{Math.min(offset+items.length,total)}</p>
      <div className="review-list">{items.map(r=><button key={r.id} className={selected?.id===r.id?"is-selected":""} onClick={()=>select(r)}><strong>{r.track_id||r.candidate_group_id||r.class_name}</strong><span>帧{r.frame_index+1} · {(r.issue_types||[]).map(t=>TYPES[t]||t).join(" / ")}</span></button>)}</div>
      <div className="button-row"><button disabled={offset===0} onClick={()=>setOffset(Math.max(0,offset-24))}>上一页</button><button disabled={offset+items.length>=total} onClick={()=>setOffset(offset+24)}>下一页</button></div>
      {selected?<div className="review-detail"><button className="review-evidence-thumb" onClick={()=>setLarge(true)}><img src={evidence} alt="Camera instance mask, projected 3D box and LiDAR evidence"/><span>放大相机 / 点云证据</span></button>{detail}</div>:null}
      <details><summary>逐轨观察汇总（前80条）</summary>{!status.actions_enabled?<p>全帧结束后汇总独立观察帧。</p>:null}{tracks.map(t=><button key={t.track_id} className="review-track" onClick={()=>{setTrack(t.track_id);setFrameFilter('');setCategory('all');setType('all');setDecision('all');setOffset(0);if(t.keyframes?.[0])select({id:t.keyframes[0].issue_id});}}>{t.track_id} · {CATEGORIES[t.category]} · {t.good_views}次有效观察</button>)}</details>
      <details><summary>操作历史 / 撤销</summary>{history.map(a=><div className="review-history" key={a.id}><span>{a.kind} · {a.status} · {a.created}</span><button disabled={a.status==='undone'||busy} onClick={()=>setConfirm({undo:a,text:`撤销 ${a.kind} 操作？若已有更新的人工修改，将拒绝覆盖。`})}>撤销</button></div>)}</details>
    </>:<p>{status?.message||"正在读取审核状态…"}</p>}
    {error?<p role="alert" className="review-warning">{error}</p>:null}
    {segmentation?createPortal(<div className="review-modal-backdrop"><div role="dialog" aria-modal="true" aria-label="七类实例分割" className="review-large"><header><strong>第 {frameIndex+1} 帧 · SAM3 七类实例</strong><div className="button-row"><button disabled={frameIndex<=0} onClick={()=>onReviewFocus?.({frame_index:frameIndex-1})}>上一帧</button><button disabled={frameIndex+1>=totalFrames} onClick={()=>onReviewFocus?.({frame_index:frameIndex+1})}>下一帧</button><button onClick={()=>setSegmentation(false)}>关闭分割</button></div></header><img className="review-segmentation-image" src={`${API_BASE}${root}/frames/${frameIndex}/segmentation`} alt="Seven class camera instance segmentation"/><p>car · person · bicycle · bus · van · motorcycle · truck。不同文本可能返回同一目标；保留原始实例用于核查，审核匹配时按点云支持去重。</p></div></div>,document.body):null}
    {confirm?createPortal(<div className="review-modal-backdrop"><div role="dialog" aria-modal="true" aria-label="确认审核处置" className="review-confirm"><h3>确认审核处置</h3><p>{confirm.text}</p>{error?<p role="alert">{error}</p>:null}<div className="button-row"><button disabled={busy} onClick={()=>confirm.undo?undo(confirm.undo):action({...confirm,confirmed:true})}>确认执行</button><button disabled={busy} onClick={()=>setConfirm(null)}>取消</button></div></div></div>,document.body):null}
    {large&&!confirm?createPortal(<div className="review-modal-backdrop"><div role="dialog" aria-modal="true" aria-label="放大审核证据" className="review-large"><header><strong>相机实例掩膜 + 投影点 + 3D框</strong><div className="button-row"><button onClick={()=>setCrop(x=>!x)}>{crop?"显示完整画面":"目标局部放大"}</button><button onClick={()=>setOverlay(x=>!x)}>{overlay?"查看原始图片":"显示掩膜与点云"}</button><button onClick={()=>setLarge(false)}>关闭证据</button></div></header><div className="review-large-body"><img src={evidence+`&crop=${crop}&overlay=${overlay}`} alt="Full resolution review evidence"/><aside>{detail}{error?<p role="alert">{error}</p>:null}</aside></div></div></div>,document.body):null}
  </section>;
}
