"""Versioned review queries, evidence rendering and explicit, undoable decisions.

Inspired by CamLabel3D postprocess.py: retain raw records, per-track operations,
manual revision history and undo snapshots. No automatic deletion is performed.
"""
from pathlib import Path
from datetime import datetime,timezone
from functools import lru_cache
from uuid import uuid4
import base64,gzip,hashlib,io,json,os,shutil,sqlite3,tempfile,threading,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
from app.services.camera_review_geometry import FrameReview,fingerprint,xyz,rotation,vec,SIGNS,canonical

def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def now():return datetime.now(timezone.utc).isoformat()
def frame_signature(payload):
    return hashlib.sha256(json.dumps(sorted((b['id'],fingerprint(b)) for b in payload.get('annotations',[]))).encode()).hexdigest()
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(temp,path)

class ReviewConflict(ValueError):pass

class CameraReviewService:
    def __init__(self,store):self.store=store;self.lock=threading.RLock();self.geometry_cache={};self.manual_initialized=set();self.snapshot_cache={}

    def locate(self,sid):
        if Path(sid).name!=sid or '..' in sid:raise ValueError('Invalid sequence')
        data=self.store.project_root;parent=self.store.scene(sid).camera_review
        active=parent/'active.json'
        if active.exists():name=load(active)['run_id']
        else:
            options=sorted(parent.glob('*/config.json'),key=lambda p:p.stat().st_mtime,reverse=True)
            if not options:raise FileNotFoundError('No camera review run; generate synchronized instance masks first')
            name=options[0].parent.name
        if Path(name).name!=name:raise ValueError('Invalid review run')
        run=parent/name;cfg=load(run/'config.json')['config'];analysis=load(run/'active_analysis.json') if (run/'active_analysis.json').exists() else None
        return data,run,cfg,analysis

    def connect(self,sid):
        data,run,cfg,active=self.locate(sid)
        if not active:raise FileNotFoundError('Camera review analysis is preparing')
        path=(run/active['path']).resolve()
        if not path.is_relative_to(run.resolve()):raise ValueError('Review database escapes run')
        # Random SQLite reads over a Windows bind mount are very slow. Published
        # snapshots are immutable; copy each new one sequentially to local /tmp.
        stat=path.stat();signature=(stat.st_mtime_ns,stat.st_size);key=str(path)
        with self.lock:
            cached=self.snapshot_cache.get(key)
            if cached is None or cached[0]!=signature or not cached[1].exists():
                folder=Path(tempfile.gettempdir())/'toolkit-camera-review';folder.mkdir(exist_ok=True)
                token=hashlib.sha256((key+str(signature)).encode()).hexdigest()[:24];local=folder/(token+'.sqlite')
                if not local.exists():shutil.copyfile(path,local.with_suffix('.tmp'));os.replace(local.with_suffix('.tmp'),local)
                self.snapshot_cache[key]=(signature,local)
                for old in sorted(folder.glob('*.sqlite'),key=lambda p:p.stat().st_mtime,reverse=True)[4:]:
                    if time.time()-old.stat().st_mtime>120:
                        try:old.unlink()
                        except OSError:pass
            path=self.snapshot_cache[key][1]
        db=sqlite3.connect(':memory:',uri=True,timeout=30);db.row_factory=sqlite3.Row
        db.execute('ATTACH DATABASE ? AS audit',(path.as_uri()+'?mode=ro&immutable=1',))
        db.execute('ATTACH DATABASE ? AS manual',(str(run/'actions.sqlite'),))
        with self.lock:
            if str(run) not in self.manual_initialized:
                db.executescript('''CREATE TABLE IF NOT EXISTS manual.decisions(issue_id TEXT PRIMARY KEY,status TEXT,last_action_id TEXT,note TEXT);
                  CREATE TABLE IF NOT EXISTS manual.actions(id TEXT PRIMARY KEY,created TEXT,kind TEXT,scope TEXT,issue_id TEXT,status TEXT,payload TEXT);
                  CREATE TABLE IF NOT EXISTS manual.overrides(issue_id TEXT PRIMARY KEY,category TEXT,issue_type TEXT,payload TEXT);''')
                self.manual_initialized.add(str(run))
        db.execute('''CREATE TEMP VIEW issues AS SELECT i.id,i.frame_index,
          COALESCE(json_extract(o.payload,'$.track_id'),i.track_id) AS track_id,
          COALESCE(json_extract(o.payload,'$.class_name'),i.class_name) AS class_name,
          COALESCE(o.category,i.category) AS category,COALESCE(o.issue_type,i.issue_type) AS issue_type,
          COALESCE(o.payload,i.payload) AS payload FROM audit.issues i LEFT JOIN manual.overrides o ON o.issue_id=i.id''')
        return db,(data,run,cfg,active)

    def status(self,sid):
        try:data,run,cfg,active=self.locate(sid)
        except FileNotFoundError as exc:return dict(available=False,message=str(exc))
        result=dict(available=True,run_id=cfg['run_id'],segmentation=load(run/'segmentation_progress.json') if (run/'segmentation_progress.json').exists() else {},
            analysis=load(run/'analysis_progress.json') if (run/'analysis_progress.json').exists() else {},
            summary=load(run/'summary.json') if (run/'summary.json').exists() else None,actions_enabled=bool(active and active['status']=='complete'),
            classes=cfg['prompts'],limits={k:cfg[k] for k in ('max_review_distance_m','fov_margin_px','min_visible_points')})
        if active:
            db,_=self.connect(sid)
            result['counts']={r[0]:r[1] for r in db.execute('SELECT category,COUNT(*) FROM issues GROUP BY category')}
            result['pending_problems']=db.execute("SELECT COUNT(*) FROM issues i LEFT JOIN manual.decisions d ON i.id=d.issue_id WHERE category='problem' AND COALESCE(d.status,'pending')='pending'").fetchone()[0]
            db.close()
        return result

    def issues(self,sid,category='problem',status='pending',track_id=None,frame=None,issue_type=None,offset=0,limit=30):
        db,_=self.connect(sid);where=[];args=[]
        for field,value in [('i.category',category),('i.track_id',track_id),('i.frame_index',frame),('i.issue_type',issue_type)]:
            if value is not None and value!='all':where.append(field+'=?');args.append(value)
        if status!='all':where.append("COALESCE(d.status,'pending')=?");args.append(status)
        clause=' WHERE '+' AND '.join(where) if where else '';join=' FROM issues i LEFT JOIN manual.decisions d ON i.id=d.issue_id'
        total=db.execute('SELECT COUNT(*)'+join+clause,args).fetchone()[0]
        rows=db.execute("SELECT i.payload,COALESCE(d.status,'pending') AS decision,d.note,d.last_action_id"+join+clause+' ORDER BY i.frame_index,i.id LIMIT ? OFFSET ?',[*args,min(100,max(1,limit)),max(0,offset)]).fetchall();items=[]
        for r in rows:
            item=json.loads(r['payload']);item.update(review_status=r['decision'],review_note=r['note'],last_action_id=r['last_action_id']);items.append(item)
        db.close();return dict(total=total,items=items,offset=offset,limit=limit)

    def tracks(self,sid,category='all',search='',limit=80):
        db,_=self.connect(sid);where=[];args=[]
        if category!='all':where.append('category=?');args.append(category)
        if search:where.append('track_id LIKE ?');args.append('%'+search+'%')
        query='SELECT payload FROM tracks'+(' WHERE '+' AND '.join(where) if where else '')+' ORDER BY CASE category WHEN \'problem\' THEN 0 WHEN \'supported\' THEN 1 ELSE 2 END,good_views DESC LIMIT ?'
        items=[json.loads(r[0]) for r in db.execute(query,[*args,min(300,limit)])];db.close();return items

    def issue(self,sid,issue_id):
        db,paths=self.connect(sid);r=db.execute("SELECT i.payload,COALESCE(d.status,'pending'),d.last_action_id FROM issues i LEFT JOIN manual.decisions d ON i.id=d.issue_id WHERE i.id=?",(issue_id,)).fetchone();db.close()
        if r is None:raise KeyError(issue_id)
        row=json.loads(r[0]);row.update(review_status=r[1],last_action_id=r[2])
        if row.get('track_id'):
            db,_=self.connect(sid);row['track_box_count']=db.execute('SELECT COUNT(*) FROM issues WHERE track_id=?',(row['track_id'],)).fetchone()[0];db.close()
        if row.get('annotation_id'):
            current=self.store._read_frame_payload(sid,row['frame_index']) or {};b=next((b for b in current.get('annotations',[]) if b['id']==row['annotation_id']),None)
            row['annotation_missing']=b is None;row['stale']=b is not None and bool(row.get('annotation_hash')) and fingerprint(b)!=row['annotation_hash']
        return row,paths

    def frame_review(self,sid,index):
        data,run,cfg,active=self.locate(sid);key=(str(run),index)
        if key not in self.geometry_cache:
            timeline=load(data/cfg['timeline'])['frames'];raw=timeline[index];name=Path(raw['lidar_path']).name;cache=next((data/f'cache/radelft/{cfg["scene"]}/points').glob('*/'+name))
            seg=json.loads(gzip.decompress((run/'segmentation'/f'{index:06d}.json.gz').read_bytes()));cal=load(data/cfg['frame_calibration']/f'{index:06d}.json')
            frame=FrameReview(np.load(cache),cal,seg,cfg);self.geometry_cache[key]=(frame,raw)
            while len(self.geometry_cache)>2:self.geometry_cache.pop(next(iter(self.geometry_cache)))
        return self.geometry_cache[key]

    def evidence(self,sid,issue_id,crop=False,overlay=True):
        row,paths=self.issue(sid,issue_id);data,run,cfg,active=paths;frame,raw=self.frame_review(sid,row['frame_index'])
        source=Path(raw['camera']['rgb']['path'])
        if not source.exists():
            source=Path(str(source).replace('/workspace-data/radelft','D:/Datasets/RaDelft'))
        image=Image.open(source).convert('RGB');rgb=np.array(image);matched=row.get('matched_instance') or {};obj=next((o for o in frame.objects if o['id']==matched.get('instance_id',matched.get('id'))),None)
        if obj and overlay:
            m=obj['mask'];rgb[m]=(rgb[m]*.55+np.array([40,220,150])*.45).astype(np.uint8)
        image=Image.fromarray(rgb);draw=ImageDraw.Draw(image);b=row.get('annotation') or row.get('candidate_box')
        if b and overlay:
            pts=(SIGNS*xyz(b['size']))@rotation(b).T+xyz(b['center']);cp=pts@frame.T[:3,:3].T+frame.T[:3,3];q=cp@frame.K.T;uv=q[:,:2]/np.maximum(cp[:,2,None],.01)
            edges=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
            for a,c in edges:
                if cp[a,2]>.2 and cp[c,2]>.2 and np.max(abs(uv[[a,c]]))<100000:draw.line([tuple(uv[a]),tuple(uv[c])],fill='#ffbf55',width=5)
            ids,_=frame.inside_ids(b);ids=ids[frame.visible[ids]]
            if len(ids)>1800:ids=ids[np.linspace(0,len(ids)-1,1800).astype(int)]
            for point in ids:
                x,y=frame.uv[point];hit=obj is not None and obj['mask'][frame.pixel[point,1],frame.pixel[point,0]]
                draw.ellipse([x-3,y-3,x+3,y+3],fill='#20edc0' if hit else '#ff486b')
        if crop:
            bounds=[]
            if obj:bounds.append(obj['bbox'])
            if b:
                projected=frame.projected_bbox(b)
                if projected is not None:bounds.append(projected)
            if bounds:
                rect=np.array(bounds);lo=rect[:,:2].min(axis=0);hi=rect[:,2:].max(axis=0);center=(lo+hi)/2
                extent=np.maximum((hi-lo)*1.5,[320,240]);a=np.maximum(0,center-extent/2);z=np.minimum([frame.w,frame.h],center+extent/2)
                if np.all(z-a>20):image=image.crop(tuple(map(int,[*a,*z])))
        stamped=Image.new('RGB',(image.width,image.height+50),'#07121f');stamped.paste(image,(0,50));image=stamped;draw=ImageDraw.Draw(image)
        text=f'frame {row["frame_index"]} / Toolbox {row["frame_index"]+1} | {row.get("track_id") or "missing candidate"} | {row["category"]}'
        try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',24)
        except OSError:font=ImageFont.load_default()
        draw.text((12,10),text,font=font,fill='white');stream=io.BytesIO();image.save(stream,format='JPEG',quality=93);return stream.getvalue()

    def _ensure_edit_layer(self,sid,run,cfg):
        """The camera-review version on top of the reviewed version (made and activated on first use)."""
        source=cfg['input_tracking_run'];current=self.store._active_layer(sid);scene=self.store.scene(sid)
        if current==source:
            layer_id=self.store.create_version(sid,'camera-review',parent=source,method='camera_review',review_run=cfg['run_id'],input_tracking_run=source)
            self.store.activate_tracking_run(sid,layer_id,dict(method='camera_review',review_run=cfg['run_id'],automatic_changes=False),0)
            return layer_id
        info=scene.read_version(current)
        if info.get('kind')!='camera-review' or info.get('parent')!=source:raise ReviewConflict('Active annotation version changed; regenerate review for the new version')
        return current

    def segmentation_evidence(self,sid,index):
        frame,raw=self.frame_review(sid,index);source=Path(raw['camera']['rgb']['path'])
        if not source.exists():source=Path(str(source).replace('/workspace-data/radelft','D:/Datasets/RaDelft'))
        image=Image.open(source).convert('RGB');rgb=np.array(image);palette={'car':(60,180,255),'person':(255,90,120),'bicycle':(70,230,150),'bus':(255,160,40),'van':(190,110,255),'motorcycle':(255,100,220),'truck':(240,220,60)}
        for obj in sorted(frame.raw_objects,key=lambda x:x['score']):
            mask=obj['mask'];rgb[mask]=(rgb[mask]*.58+np.array(palette[obj['class_name']])*.42).astype(np.uint8)
        image=Image.fromarray(rgb);draw=ImageDraw.Draw(image)
        try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
        except OSError:font=ImageFont.load_default()
        for obj in frame.raw_objects:
            x1,y1,x2,y2=obj['bbox'];color=palette[obj['class_name']];draw.rectangle((x1,y1,x2,y2),outline=color,width=2)
            label=f'{obj["class_name"]} {obj["score"]:.2f}';y=max(0,y1-24);draw.rectangle((x1,y,x1+max(100,len(label)*12),y+24),fill='#07121f');draw.text((x1+2,y),label,font=font,fill=color)
        stamped=Image.new('RGB',(image.width,image.height+40),'#07121f');stamped.paste(image,(0,40));draw=ImageDraw.Draw(stamped)
        draw.text((12,8),f'Toolbox frame {index+1} | SAM3 seven prompts | {len(frame.objects)} instances (overlapping prompts retained)',font=font,fill='white')
        out=io.BytesIO();stamped.save(out,format='JPEG',quality=93);return out.getvalue()

    def _write_frame(self,sid,index,payload):
        path=self.store._write_frame_path(sid,index);save(path,payload);self.store._cache.pop(sid,None);self.store.notify_write(sid,index)

    def prepare_manual_edit(self,sid):
        with self.lock:
            data,run,cfg,active=self.locate(sid)
            if not active or active['status']!='complete':raise ReviewConflict('Full-scene analysis must complete before manual editing')
            return dict(layer_id=self._ensure_edit_layer(sid,run,cfg),source_preserved=True)

    @staticmethod
    def _replace(payload,before,after):
        remove={b['id'] for b in before};replacement={b['id']:b for b in after};rows=[]
        for b in payload.get('annotations',[]):
            if b['id'] in remove:
                if b['id'] in replacement:rows.append(replacement.pop(b['id']))
            else:rows.append(b)
        rows.extend(replacement.values());return dict(payload,annotations=rows)

    def action(self,sid,issue_id,request):
        with self.lock:
            row,paths=self.issue(sid,issue_id);data,run,cfg,active=paths
            if active['status']!='complete':raise ReviewConflict('Full-scene analysis is still running; actions unlock after it completes')
            kind=request['action'];scope=request.get('scope','box');note=request.get('note','')[:1000]
            if kind not in ('accept','ignore','delete_box','delete_track','correct_box','add_box'):raise ValueError('Unknown review action')
            if kind not in ('accept','ignore') and not request.get('confirmed'):raise ValueError('An explicit confirmation is required for annotation changes')
            db,_=self.connect(sid)
            if scope=='track' or kind=='delete_track':
                if not row.get('track_id'):raise ValueError('A camera-only candidate has no annotation track')
                targets=[json.loads(r[0]) for r in db.execute('SELECT payload FROM issues WHERE track_id=?',(row['track_id'],))]
            else:targets=[row]
            if kind=='correct_box' and request.get('propagate_size'):
                if not row.get('track_id'):raise ValueError('Track-wide size changes require a track ID')
                targets=[json.loads(r[0]) for r in db.execute('SELECT payload FROM issues WHERE track_id=?',(row['track_id'],))]
            changes=[];action_id=uuid4().hex
            for target in targets:
                index=target['frame_index'];payload=self.store._read_frame_payload(sid,index) or dict(frame_index=index,annotations=[]);original=next((b for b in payload.get('annotations',[]) if b['id']==target.get('annotation_id')),None)
                if kind=='accept' and original is not None and target.get('annotation_hash') and fingerprint(original)!=target['annotation_hash']:raise ReviewConflict('Box changed after analysis; recheck before accepting')
                if kind=='ignore':continue
                if kind=='accept':
                    if original is not None:
                        after=dict(original,tracking=dict(original.get('tracking') or {},review_status='manual_accepted',manual_reviewed=True,
                            camera_review=dict(issue_id=target['id'],decision='accepted',evidence_category=target['category'],action_id=action_id)))
                        changes.append(dict(frame_index=index,before=[original],after=[after],before_hash=frame_signature(payload),after_hash=frame_signature(payload)))
                    continue
                if kind!='add_box' and original is None:raise ReviewConflict('Box no longer exists; refresh or undo the earlier decision')
                if original is not None and target.get('annotation_hash') and fingerprint(original)!=target['annotation_hash']:raise ReviewConflict('Box was edited after analysis. Recheck it before this operation.')
                before=[original] if original else [];after=[]
                if kind in ('correct_box','add_box'):
                    edits=request.get('box') or {};source=original or row.get('candidate_box')
                    if not source:raise ValueError('No geometry is available for this candidate')
                    updated=dict(source)
                    allowed=('class_name','center','size','yaw','roll','pitch')
                    for k in allowed:
                        if k in edits and (index==row['frame_index'] or k in ('size','class_name')):updated[k]=edits[k]
                    if canonical(updated['class_name'])=='person':updated['class_name']='pedestrian'
                    if canonical(updated['class_name']) not in cfg['prompts']:raise ValueError('Unknown review class')
                    vals=np.r_[xyz(updated['center']),xyz(updated['size']),[updated.get(k,0) for k in ('roll','pitch','yaw')]]
                    if not np.isfinite(vals).all() or np.min(xyz(updated['size']))<=.1 or np.max(xyz(updated['size']))>50:raise ValueError('Box values must be finite and dimensions must be 0.1–50m')
                    if original is None:
                        if request.get('track_id') and any(b.get('track_id')==request['track_id'] for b in payload.get('annotations',[])):raise ValueError('This frame already contains that track ID; correct its existing box instead of creating a duplicate')
                        updated.update(id='manual-camera-'+uuid4().hex[:12],track_id=request.get('track_id') or 'MAN-'+uuid4().hex[:8],score=float(row.get('metrics',{}).get('camera_score',1.)),coord_frame='lidar')
                    updated.update(source_model='manual',source_stage='manual',track_locked=True)
                    pose=np.load(data/cfg['poses'])['T_map_from_lidar'][index];updated.update(world_center=vec(pose[:3,:3]@xyz(updated['center'])+pose[:3,3]),world_frame='Scene6_lidar_map_v1',world_rotation_xyzw=Rotation.from_matrix(pose[:3,:3]@rotation(updated)).as_quat().tolist())
                    updated['tracking']=dict(updated.get('tracking') or {},manual_camera_review_action=action_id,manual_reviewed=True)
                    updated.pop('estimated',None);updated.pop('needs_manual_adjustment',None);after=[updated]
                next_payload=self._replace(payload,before,after)
                changes.append(dict(frame_index=index,before=before,after=after,before_hash=frame_signature(payload),after_hash=frame_signature(next_payload)))
            previous=[dict(issue_id=t['id'],row=dict(db.execute('SELECT * FROM manual.decisions WHERE issue_id=?',(t['id'],)).fetchone() or {}),override=dict(db.execute('SELECT * FROM manual.overrides WHERE issue_id=?',(t['id'],)).fetchone() or {})) for t in targets]
            record=dict(id=action_id,kind=kind,scope=scope,created=now(),issue_id=issue_id,changes=changes,previous_decisions=previous,note=note)
            db.execute('INSERT INTO manual.actions VALUES(?,?,?,?,?,?,?)',(action_id,record['created'],kind,scope,issue_id,'applying',json.dumps(record,ensure_ascii=False)));db.commit()
            save(run/'manual_actions'/f'{action_id}.json',dict(record,status='applying'))
            if changes:self._ensure_edit_layer(sid,run,cfg)
            for change in changes:
                payload=self.store._read_frame_payload(sid,change['frame_index']) or {'annotations':[]}
                if frame_signature(payload)!=change['before_hash']:raise ReviewConflict('Annotation changed during operation; undo the partial action before retrying')
                self._write_frame(sid,change['frame_index'],self._replace(payload,change['before'],change['after']))
            status='accepted' if kind=='accept' else 'ignored' if kind=='ignore' else 'resolved'
            if kind=='add_box' and changes:
                added=changes[0]['after'][0];mapped=dict(row,annotation_id=added['id'],track_id=added['track_id'],annotation=added,
                    annotation_hash=fingerprint(added),category='uncertain',issue_types=['manual_box_added'],reasons=['new_manual_box_requires_camera_recheck'])
                db.execute('INSERT OR REPLACE INTO manual.overrides VALUES(?,?,?,?)',(issue_id,mapped['category'],mapped['issue_types'][0],json.dumps(mapped,ensure_ascii=False)))
            for target in targets:db.execute('INSERT OR REPLACE INTO manual.decisions VALUES(?,?,?,?)',(target['id'],status,action_id,note))
            db.execute("UPDATE manual.actions SET status='done' WHERE id=?",(action_id,));db.commit();db.close()
            save(run/'manual_actions'/f'{action_id}.json',dict(record,status='done'))
            return dict(action_id=action_id,status=status,changed_frames=len(changes),affected_issues=len(targets),annotation_id=changes[0]['after'][0]['id'] if changes and changes[0]['after'] else None)

    def undo(self,sid,action_id,confirmed=False):
        if not confirmed:raise ValueError('Confirm undo before restoring annotations')
        with self.lock:
            db,paths=self.connect(sid);record=db.execute('SELECT status,payload FROM manual.actions WHERE id=?',(action_id,)).fetchone()
            if record is None:raise KeyError(action_id)
            if record[0]=='undone':raise ReviewConflict('This action was already undone')
            action=json.loads(record[1])
            for previous in action['previous_decisions']:
                current=db.execute('SELECT last_action_id FROM manual.decisions WHERE issue_id=?',(previous['issue_id'],)).fetchone()
                permitted={action_id}
                if record[0]=='applying':permitted.add(previous['row'].get('last_action_id'))
                if current is not None and current[0] not in permitted:raise ReviewConflict('Newer review decisions exist; undo cannot overwrite them')
            for change in action['changes']:
                payload=self.store._read_frame_payload(sid,change['frame_index']) or {'annotations':[]};sig=frame_signature(payload)
                if sig not in (change['after_hash'],change['before_hash']):raise ReviewConflict('Newer manual edits exist; undo cannot overwrite them')
            for change in reversed(action['changes']):
                payload=self.store._read_frame_payload(sid,change['frame_index']) or {'annotations':[]}
                if frame_signature(payload)==change['after_hash']:self._write_frame(sid,change['frame_index'],self._replace(payload,change['after'],change['before']))
            for previous in action['previous_decisions']:
                d=previous['row']
                if d:db.execute('INSERT OR REPLACE INTO manual.decisions VALUES(?,?,?,?)',(d['issue_id'],d['status'],d['last_action_id'],d['note']))
                else:db.execute('DELETE FROM manual.decisions WHERE issue_id=?',(previous['issue_id'],))
                o=previous.get('override')
                if o:db.execute('INSERT OR REPLACE INTO manual.overrides VALUES(?,?,?,?)',(o['issue_id'],o['category'],o['issue_type'],o['payload']))
                else:db.execute('DELETE FROM manual.overrides WHERE issue_id=?',(previous['issue_id'],))
            db.execute("UPDATE manual.actions SET status='undone' WHERE id=?",(action_id,));db.commit();db.close();save(paths[1]/'manual_actions'/f'{action_id}.json',dict(action,status='undone'));return dict(status='undone',action_id=action_id)

    def history(self,sid):
        db,_=self.connect(sid);rows=[dict(r) for r in db.execute('SELECT id,created,kind,scope,issue_id,status FROM manual.actions ORDER BY created DESC LIMIT 50')];db.close();return rows

    def recheck(self,sid,issue_id):
        row,paths=self.issue(sid,issue_id);data,run,cfg,active=paths
        if not row.get('annotation_id'):raise ValueError('A missing-box candidate cannot be rechecked until a box is added')
        payload=self.store._read_frame_payload(sid,row['frame_index']);box=next((b for b in payload['annotations'] if b['id']==row['annotation_id']),None)
        if box is None:raise ReviewConflict('Box has been deleted')
        frame,_=self.frame_review(sid,row['frame_index']);new=frame.evaluate_box(box);new.update(id=row['id'],frame_index=row['frame_index'],toolbox_frame=row['frame_index']+1,rechecked_at=now())
        db,_=self.connect(sid);db.execute('INSERT OR REPLACE INTO manual.overrides VALUES(?,?,?,?)',(issue_id,new['category'],new['issue_types'][0],json.dumps(new,ensure_ascii=False)));db.commit();db.close();return new
