"""Streaming, versioned camera audit over frozen 3D tracks; never edits labels."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,gzip,hashlib,json,sqlite3,sys,time
from collections import Counter,defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'services/api'))
from app.services.camera_review_geometry import FrameReview,fingerprint
from radelft_camera_review_segment import load,prepare,digest
from radelft_annotation_v2_raw import save

def issue_id(frame,row):
    source=row.get('annotation_id') or row['matched_instance']['id']
    return hashlib.sha256(f'{frame}:{source}'.encode()).hexdigest()[:24]

def init_db(path):
    path.parent.mkdir(parents=True,exist_ok=True);db=sqlite3.connect(path);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=NORMAL')
    db.executescript('''CREATE TABLE IF NOT EXISTS issues(id TEXT PRIMARY KEY,frame_index INTEGER,track_id TEXT,class_name TEXT,category TEXT,issue_type TEXT,payload TEXT);
      CREATE INDEX IF NOT EXISTS issues_category ON issues(category,frame_index);CREATE INDEX IF NOT EXISTS issues_track ON issues(track_id,frame_index);
      CREATE TABLE IF NOT EXISTS frames(frame_index INTEGER PRIMARY KEY,boxes INTEGER,candidates INTEGER);
      CREATE TABLE IF NOT EXISTS tracks(track_id TEXT PRIMARY KEY,category TEXT,good_views INTEGER,payload TEXT);
      CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);''');return db

def publish_snapshot(db,run,analysis,version,count,status='running'):
    # Windows writes the working DB. Docker reads a closed, immutable snapshot;
    # WAL/shared-memory locking must never cross the Windows/Linux boundary.
    target=analysis/f'review_snapshot_{count:06d}.sqlite';temporary=target.with_suffix('.tmp')
    replica=sqlite3.connect(temporary);db.backup(replica);replica.execute('PRAGMA journal_mode=DELETE');replica.close();os.replace(temporary,target)
    save(run/'active_analysis.json',dict(version=version,path=target.relative_to(run).as_posix(),working_database=f'analysis/{version}/review.sqlite',status=status))
    older=sorted(analysis.glob('review_snapshot_*.sqlite'))[:-2]
    for path in older:
        if path.resolve().parent==analysis.resolve():
            try:path.unlink()
            except OSError:pass

def aggregate(db,cfg,poses):
    grouped=defaultdict(list);missing=[]
    for raw, in db.execute('SELECT payload FROM issues ORDER BY frame_index'):
        row=json.loads(raw)
        if row.get('track_id'):grouped[row['track_id']].append(row)
        elif row.get('candidate_world_center'):missing.append(row)
    trackcounts=Counter();updates=[]
    for uid,rows in grouped.items():
        views=[];last=-100
        for r in rows:
            if r['metrics'].get('good_view') and r['frame_index']-last>=cfg.get('track_view_spacing_frames',5):views.append(r);last=r['frame_index']
        counts=Counter(r['category'] for r in views);n=len(views);state='uncertain'
        if n>=cfg.get('track_min_good_views',3):
            if counts['supported']/n>=.7 and counts['problem']/n<.15:state='supported'
            elif counts['problem']>=3 and counts['problem']/n>=.4:state='problem'
        selected=sorted(views,key=lambda r:(r['category']!='problem',-r['metrics'].get('projected_area_px',0)))[:8]
        precision=[r['metrics']['point_in_instance_mask_ratio'] for r in views if 'point_in_instance_mask_ratio' in r['metrics']]
        result=dict(track_id=uid,category=state,total_frames=len(rows),good_views=n,view_category_counts=counts,
            median_point_mask_ratio=float(np.median(precision)) if precision else None,class_name=rows[0]['class_name'],
            keyframes=[dict(issue_id=r['id'],frame_index=r['frame_index'],category=r['category'],issue_types=r['issue_types']) for r in selected],
            semantics='Evidence category, not a measured accuracy probability',reason='no_good_observations' if not n else 'insufficient_independent_camera_views' if n<3 else 'temporal_camera_consistency')
        db.execute('INSERT OR REPLACE INTO tracks VALUES(?,?,?,?)',(uid,state,n,json.dumps(result,ensure_ascii=False)));trackcounts[state]+=1
    # Associate only review candidates in the fixed map; these are NOT annotation track IDs.
    groups=[]
    for row in missing:
        p=np.array(list(row['candidate_world_center'].values()));frame=row['frame_index'];best=None;error=1e9
        for g in groups:
            gap=frame-g['last_frame']
            if gap<1 or gap>5 or g['class_name']!=row['class_name']:continue
            predicted=g['position']+g['velocity']*gap*.1;dist=np.linalg.norm(predicted-p)
            if dist<min(3.,.9+.4*gap) and dist<error:best=g;error=dist
        if best is None:
            best=dict(id=f'MISSING-VIEW-{len(groups)+1:05d}',class_name=row['class_name'],last_frame=frame,position=p,velocity=np.zeros(3),rows=[]);groups.append(best)
        elif frame>best['last_frame']:
            v=(p-best['position'])/((frame-best['last_frame'])*.1);best['velocity']=.5*best['velocity']+.5*v
        best['position']=p;best['last_frame']=frame;best['rows'].append(row)
    for g in groups:
        for row in g['rows']:
            row['candidate_group_id']=g['id'];row['candidate_group_hits']=len(g['rows'])
            if len(g['rows'])<3:row['category']='uncertain';row['reasons'].append('missing_candidate_not_temporally_confirmed')
            db.execute('UPDATE issues SET category=?,payload=? WHERE id=?',(row['category'],json.dumps(row,ensure_ascii=False),row['id']))
    db.commit();return dict(track_categories=trackcounts,missing_candidate_groups=len(groups),confirmed_missing_groups=sum(len(g['rows'])>=3 for g in groups))

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/pipelines/radelft_scene6_camera_review_v1.json');p.add_argument('--watch',action='store_true');args=p.parse_args();cfg=load(args.config)
    data,run,timeline=prepare(cfg);source=ROOT/'services/api/app/services/camera_review_geometry.py';version=hashlib.sha256((source.read_text()+Path(__file__).read_text()+json.dumps(cfg,sort_keys=True)).encode()).hexdigest()[:16]
    analysis=run/'analysis'/version;analysis.mkdir(parents=True,exist_ok=True);db=init_db(analysis/'review.sqlite');poses=np.load(data/cfg['poses']);cache={p.name:p for p in (data/f'cache/radelft/{cfg["scene"]}/points').glob('*/*.npy')}
    completed={r[0] for r in db.execute('SELECT frame_index FROM frames')};started=time.monotonic()
    publish_snapshot(db,run,analysis,version,len(completed))
    while len(completed)<len(timeline):
        pending=[p for p in (run/'segmentation').glob('*.json.gz') if int(p.name.split('.')[0]) not in completed]
        if not pending:
            if not args.watch:break
            time.sleep(3);continue
        for file in sorted(pending):
            i=int(file.name.split('.')[0]);seg=json.loads(gzip.decompress(file.read_bytes()));boxes=load(run/'baseline/frames'/f'{i:06d}.json')['annotations']
            if seg.get('unavailable'):
                rows=[dict(annotation_id=b['id'],track_id=b.get('track_id'),class_name=b['class_name'],category='uncertain',issue_types=['camera_unavailable'],reasons=['camera_unavailable'],metrics={'good_view':False},annotation=b,annotation_hash=fingerprint(b),review_status='pending') for b in boxes]
            else:
                points=np.load(cache[Path(timeline[i]['lidar_path']).name]);cal=load(data/cfg['frame_calibration']/f'{i:06d}.json');frame=FrameReview(points,cal,seg,cfg)
                rows=[frame.evaluate_box(b) for b in boxes]+frame.missing_candidates(boxes,poses['T_map_from_lidar'][i])
            candidates=0
            for row in rows:
                row.update(id=issue_id(i,row),frame_index=i,toolbox_frame=i+1,review_run=cfg['run_id'],analysis_version=version)
                if row.get('annotation'):
                    row['annotation']={k:v for k,v in row['annotation'].items() if k in ('id','track_id','class_name','center','size','roll','pitch','yaw','score','source_stage','source_model')}
                else:candidates+=1
                db.execute('INSERT OR REPLACE INTO issues VALUES(?,?,?,?,?,?,?)',(row['id'],i,row.get('track_id'),row['class_name'],row['category'],row['issue_types'][0],json.dumps(row,ensure_ascii=False,allow_nan=False)))
            db.execute('INSERT OR REPLACE INTO frames VALUES(?,?,?)',(i,len(boxes),candidates));db.commit();completed.add(i)
            if len(completed)%32==0 or len(completed)<4:
                publish_snapshot(db,run,analysis,version,len(completed))
                status=dict(status='running',frames_done=len(completed),frames_total=len(timeline),last_frame=i,elapsed_seconds=round(time.monotonic()-started,1))
                save(run/'analysis_progress.json',status);print(json.dumps(status),flush=True)
    if len(completed)==len(timeline):
        summary=aggregate(db,cfg,poses);summary.update(status='complete',frames=len(completed),analysis_version=version,
            box_categories=dict(db.execute('SELECT category,COUNT(*) FROM issues GROUP BY category')),issue_types=dict(db.execute('SELECT issue_type,COUNT(*) FROM issues GROUP BY issue_type')),
            automatic_annotation_changes=False,definitions=dict(supported='Strong camera/LiDAR agreement',problem='Review candidate; no automatic delete/correction',uncertain='Out of view/occluded/insufficient or inconclusive evidence'))
        save(analysis/'summary.json',summary);save(run/'summary.json',summary);save(run/'analysis_progress.json',dict(status='complete',frames_done=len(completed),frames_total=len(timeline)))
        publish_snapshot(db,run,analysis,version,len(completed),'complete');print(json.dumps(summary),flush=True)
    db.close()

if __name__=='__main__':main()
