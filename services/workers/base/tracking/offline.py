"""LiDAR-only offline annotation tracking in a fixed, full-SE3 scene map.

Adapted from CamLabel3D core/tracking.py (same-class Hungarian assignment,
motion prediction and tracklet gap closing) and trajectory_compare.py (offline
forward/backward trajectory smoothing). Camera 2D costs are deliberately absent.
Measurements, interpolation and past/future propagation remain distinguishable.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import math
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
from tracking.yaw import smooth_track_yaw, yaw_metadata


def xyz(value):return np.array([float(value[k]) for k in 'xyz'])
def vec(value):return dict(zip('xyz',map(float,value)))
def wrap_axis(angle):return (angle+np.pi/2)%np.pi-np.pi/2
def rotation(box):return Rotation.from_euler('xyz',[box.get('roll',0),box.get('pitch',0),box.get('yaw',0)]).as_matrix()


def weighted_median(values,weights):
    a=np.asarray(values);w=np.asarray(weights)
    if a.ndim==1:
        order=np.argsort(a);return float(a[order[np.searchsorted(np.cumsum(w[order]),w.sum()/2)]])
    return np.array([weighted_median(a[:,k],w) for k in range(a.shape[1])])


def robust_line(times,positions,weights=None):
    t=np.asarray(times)-times[-1];p=np.asarray(positions);w=np.ones(len(t)) if weights is None else np.asarray(weights).copy()
    if len(t)<2 or np.ptp(t)<1e-5:return p[-1].copy(),np.zeros(3)
    A=np.column_stack([np.ones(len(t)),t]);base=w.copy()
    for _ in range(4):
        fit=np.linalg.lstsq(A*np.sqrt(w[:,None]),p*np.sqrt(w[:,None]),rcond=None)[0]
        error=np.linalg.norm(p-A@fit,axis=1);w=base*np.minimum(1,.35/np.maximum(error,1e-8))
    return fit[0],fit[1]


def oriented_iou(a,ar,ad,b,br,bd):
    """BEV polygon intersection with vertical overlap, used only for association."""
    corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    def polygon(p,r,d):
        yaw=math.atan2(r[1,0],r[0,0]);c,s=np.cos(yaw),np.sin(yaw)
        return (corners*d[:2]/2)@np.array([[c,s],[-s,c]])+p[:2]
    poly=polygon(a,ar,ad);clip=polygon(b,br,bd)
    cross=lambda x,y:x[0]*y[1]-x[1]*y[0]
    for c,d in zip(clip,np.roll(clip,-1,axis=0)):
        output=[]
        for p,q in zip(poly,np.roll(poly,-1,axis=0)):
            pin=cross(d-c,p-c)>=-1e-9;qin=cross(d-c,q-c)>=-1e-9
            if pin:output.append(p)
            if pin!=qin:
                denominator=cross(q-p,d-c)
                if abs(denominator)>1e-9:output.append(p+(q-p)*cross(c-p,d-c)/denominator)
        poly=np.asarray(output)
        if len(poly)<3:return 0.
    area=abs(np.dot(poly[:,0],np.roll(poly[:,1],1))-np.dot(poly[:,1],np.roll(poly[:,0],1)))/2
    height=max(0,min(a[2]+ad[2]/2,b[2]+bd[2]/2)-max(a[2]-ad[2]/2,b[2]-bd[2]/2))
    intersection=area*height
    return float(intersection/max(np.prod(ad)+np.prod(bd)-intersection,1e-9))


@dataclass
class Observation:
    frame:int
    time:float
    box:dict
    position:np.ndarray
    orientation:np.ndarray
    dims:np.ndarray
    distance:float

    @property
    def score(self):return 1. if self.box.get('source_model')=='manual' else float(self.box['score'])


@dataclass
class Track:
    uid:str
    category:str
    observations:list=field(default_factory=list)
    locked_id:str|None=None
    speed_limit:float|None=None

    def predict(self,t):
        recent=self.observations[-9:];last=recent[-1]
        if len(recent)<3:return last.position.copy(),np.zeros(3)
        p,v=robust_line(np.array([o.time for o in recent]),np.array([o.position for o in recent]),np.array([o.score**2 for o in recent]))
        limit=self.speed_limit or {'Vehicle':35,'Pedestrian':4,'Bicycle':15}.get(self.category,20)
        speed=np.linalg.norm(v)
        if speed>limit:v*=limit/speed
        return p+v*(t-last.time),v


def smooth_rts(times,positions,scores,distances,category):
    """3D extension of CamLabel3D's trajectory_compare._fit_kalman_rts."""
    n=len(times);H=np.column_stack([np.eye(3),np.zeros((3,3))]);I=np.eye(6)
    state=np.r_[positions[0],np.zeros(3)];P=np.diag([1.]*3+[16.]*3);xf=[state.copy()];pf=[P.copy()];xp=[state.copy()];pp=[P.copy()];Fs=[I]
    accel={'Vehicle':1.2,'Pedestrian':1.8,'Bicycle':2.}.get(category,1.5)
    for k in range(1,n):
        dt=max(.001,times[k]-times[k-1]);F=I.copy();F[:3,3:]=np.eye(3)*dt
        Q=np.block([[np.eye(3)*dt**4/4,np.eye(3)*dt**3/2],[np.eye(3)*dt**3/2,np.eye(3)*dt**2]])*accel**2
        pred=F@state;cov=F@P@F.T+Q
        sigma=(.10+.004*distances[k])/max(.4,scores[k]);noise=np.eye(3)*sigma**2
        innovation=positions[k]-H@pred
        # Robust update prevents isolated detector jumps from dragging a track.
        noise*=max(1,np.linalg.norm(innovation)/.7)
        K=np.linalg.solve((H@cov@H.T+noise).T,(cov@H.T).T).T
        state=pred+K@innovation;P=(I-K@H)@cov@(I-K@H).T+K@noise@K.T
        xp.append(pred);pp.append(cov);Fs.append(F);xf.append(state.copy());pf.append(P.copy())
    xs=np.array(xf)
    for k in range(n-2,-1,-1):
        gain=np.linalg.solve(pp[k+1].T,(pf[k]@Fs[k+1].T).T).T
        xs[k]=xf[k]+gain@(xs[k+1]-xp[k+1])
    return xs


class OfflineLidarTracker:
    def __init__(self):self.report={}

    def run(self,frames,config=None,progress=None,cancelled=None,support_provider=None):
        cfg=dict(input_score_threshold=.5,max_missed_frames=10,association_distance_m=3.,min_hits=3,
                 max_fill_gap_frames=30,backfill_frames=50,forward_frames=20,max_range_m=60.,require_point_support=True)
        cfg.update({k:v for k,v in (config or {}).items() if v is not None})
        frames=sorted(frames,key=lambda f:f['frame_index']);by_frame={f['frame_index']:f for f in frames}
        if len(by_frame)!=len(frames):raise ValueError('Duplicate input frames')
        if any(b['timestamp']<=a['timestamp'] for a,b in zip(frames[:-1],frames[1:])):raise ValueError('Tracking requires strictly increasing timestamps')
        poses={};inverse={};counts=Counter();rejections=[];observations={}
        def check():
            if cancelled and cancelled():raise RuntimeError('Tracking cancelled')
        def tick(done,index):
            check()
            if progress:progress(min(len(frames),int(done)),len(frames),index)
        for frame in frames:
            index=frame['frame_index'];T=np.asarray(frame.get('ego_pose'),dtype=float)
            if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[:3,:3]@T[:3,:3].T,np.eye(3),atol=1e-5):
                raise ValueError(f'Full LiDAR-to-map SE3 is required for every frame; missing/invalid at {index}')
            poses[index]=T;inverse[index]=np.linalg.inv(T);items=[]
            for raw in frame['annotations']:
                counts['input_boxes']+=1;manual=raw.get('source_model')=='manual'
                if not manual and float(raw['score'])<=cfg['input_score_threshold']:
                    counts['below_score_gate']+=1;continue
                box=dict(raw);dims=xyz(box['size']);p=xyz(box['center']);R=rotation(box);category=box['class_name']
                if category in ['Vehicle','Bicycle'] and dims[1]>dims[0]:dims=dims[[1,0,2]];R=R@Rotation.from_euler('z',np.pi/2).as_matrix()
                bounds={'Vehicle':([1.4,.65,.55],[18,3.6,4.8]),'Pedestrian':([.15,.15,.65],[1.7,1.7,2.6]),'Bicycle':([.45,.18,.55],[3.5,2.2,2.8])}.get(category,([.1]*3,[20]*3))
                bounds=cfg.get('class_size_bounds',{}).get(category,bounds)
                if not np.isfinite(np.r_[p,dims]).all() or np.any(dims<bounds[0]) or np.any(dims>bounds[1]):
                    counts['class_size_outliers']+=1;rejections.append(dict(frame_index=index,id=box['id'],reason='implausible_class_dimensions'));continue
                if np.linalg.norm(p[:2])<2.5 and not manual:
                    counts['ego_near_rejected']+=1;continue
                items.append(Observation(index,float(frame['timestamp']),box,T[:3,:3]@p+T[:3,3],T[:3,:3]@R,dims,float(np.linalg.norm(p))))
                counts['eligible_observations']+=1
            observations[index]=items
        tracks=[];next_id=1
        for number,frame in enumerate(frames):
            index=frame['frame_index'];items=observations[index];active=[t for t in tracks if index-t.observations[-1].frame<=cfg['max_missed_frames']]
            cost=np.full((len(active),len(items)),1e6)
            for ti,track in enumerate(active):
                predicted,velocity=track.predict(frame['timestamp']);last=track.observations[-1];dims=np.median([o.dims for o in track.observations[-9:]],axis=0)
                for di,item in enumerate(items):
                    if item.box['class_name']!=track.category:continue
                    locked=item.box.get('track_id') if item.box.get('source_model')=='manual' or item.box.get('track_locked') else None
                    if locked and track.locked_id and locked!=track.locked_id:continue
                    dt=item.time-last.time;distance=np.linalg.norm(item.position-predicted);ratio=np.max(np.maximum(item.dims/dims,dims/item.dims))
                    gate=min(cfg['association_distance_m'],.65+.008*item.distance+.7*dt)
                    if len(track.observations)<3:gate=min(cfg['association_distance_m'],1.2+dt*{'Vehicle':16,'Pedestrian':3,'Bicycle':8}.get(track.category,8))
                    if distance>gate or abs(item.position[2]-predicted[2])>1.0 or ratio>1.9:continue
                    angle=abs(wrap_axis(math.atan2(item.orientation[1,0],item.orientation[0,0])-math.atan2(last.orientation[1,0],last.orientation[0,0])))
                    iou=oriented_iou(predicted,last.orientation,dims,item.position,item.orientation,item.dims)
                    cost[ti,di]=.60*distance/gate+.17*(1-iou)+.15*np.mean(abs(np.log(item.dims/dims)))+.08*angle/(np.pi/2)
            matched=set()
            if cost.size:
                rr,cc=linear_sum_assignment(cost)
                for ti,di in zip(rr,cc):
                    if cost[ti,di]>=1e5:continue
                    active[ti].observations.append(items[di]);matched.add(di)
                    if items[di].box.get('source_model')=='manual' and items[di].box.get('track_id'):active[ti].locked_id=items[di].box['track_id']
            for di,item in enumerate(items):
                if di not in matched:
                    locked=item.box.get('track_id') if item.box.get('source_model')=='manual' or item.box.get('track_locked') else None
                    tracks.append(Track(f'{cfg.get("track_id_prefix", "")}L{next_id:05d}',item.box['class_name'],[item],locked,cfg.get('class_speed_limits',{}).get(item.box['class_name'])));next_id+=1
            if number%20==0:tick(number*.32,index)
        # Offline tracklet joining uses both ends; it never merges overlapping lifetimes.
        for _ in range(3):
            check();links=[]
            for ai,a in enumerate(tracks):
                if len(a.observations)<2:continue
                ap,av=a.predict(a.observations[-1].time);ad=np.median([o.dims for o in a.observations],axis=0)
                for bi,b in enumerate(tracks):
                    if ai==bi or a.category!=b.category or b.observations[0].frame<=a.observations[-1].frame:continue
                    gap=b.observations[0].frame-a.observations[-1].frame
                    if gap>80 or len(b.observations)<2:continue
                    if a.locked_id and b.locked_id and a.locked_id!=b.locked_id:continue
                    bd=np.median([o.dims for o in b.observations],axis=0)
                    if np.max(np.maximum(ad/bd,bd/ad))>1.5:continue
                    bt=b.observations[0].time;bp,bv=robust_line(np.array([o.time for o in b.observations[:9]]),np.array([o.position for o in b.observations[:9]]));bp-=bv*(b.observations[min(8,len(b.observations)-1)].time-bt)
                    dt=bt-a.observations[-1].time;stationary=np.linalg.norm(av)<.55 and np.linalg.norm(bv)<.55
                    if stationary:
                        error=np.linalg.norm(weighted_median([o.position for o in a.observations],[o.score**2 for o in a.observations])-weighted_median([o.position for o in b.observations],[o.score**2 for o in b.observations]));gate=.7
                    else:
                        if gap>max(cfg['max_missed_frames']*2,20):continue
                        error=max(np.linalg.norm(ap+av*dt-bp),np.linalg.norm(bp-bv*dt-ap));gate=min(2.,.6+.35*dt)
                    if error<gate:links.append((error/gate,ai,bi))
            used=set();removed=set()
            for _,ai,bi in sorted(links):
                if ai in used or bi in used:continue
                a,b=tracks[ai],tracks[bi];a.observations.extend(b.observations);a.observations.sort(key=lambda o:o.frame);a.locked_id=a.locked_id or b.locked_id
                used.update([ai,bi]);removed.add(bi);counts['tracklets_merged']+=1
            tracks=[t for i,t in enumerate(tracks) if i not in removed]
            if not removed:break
        candidates={i:[] for i in by_frame};summaries=[]
        for ti,track in enumerate(tracks):
            check();obs=track.observations
            if len(obs)<cfg['min_hits'] and not track.locked_id:
                counts['unconfirmed_tracks']+=1;rejections.extend(dict(frame_index=o.frame,id=o.box['id'],reason='insufficient_temporal_confirmation') for o in obs);continue
            weights=np.array([o.score**2 for o in obs]);dims=np.array([o.dims for o in obs]);middle=weighted_median(dims,weights)
            deviation=np.abs(np.log(dims/middle));mad=np.median(deviation,axis=0);good=(deviation<=np.maximum(.22,4*mad)).all(axis=1)
            excluded=[o for o,g in zip(obs,good) if not g];counts['track_size_outliers']+=len(excluded)
            rejections.extend(dict(frame_index=o.frame,id=o.box['id'],reason='track_dimension_outlier') for o in excluded)
            obs=[o for o,g in zip(obs,good) if g]
            if len(obs)<cfg['min_hits'] and not track.locked_id:continue
            weights=np.array([o.score**2 for o in obs]);manual=[o for o in obs if o.box.get('source_model')=='manual']
            fixed=weighted_median([o.dims for o in manual],[1.]*len(manual)) if manual else weighted_median([o.dims for o in obs],weights)
            times=np.array([o.time for o in obs]);positions=np.array([o.position for o in obs]);distance=np.array([o.distance for o in obs]);scores=np.array([o.score for o in obs]);anchor=weighted_median(positions,weights)
            p,v=robust_line(times,positions,weights);span=times[-1]-times[0];spread=float(np.quantile(np.linalg.norm(positions-anchor,axis=1),.9));speed=float(np.linalg.norm(v));static_limit=.30 if track.category=='Pedestrian' else .50
            stationary=span>=.8 and speed<static_limit and spread<.65+.003*np.median(distance)
            dynamic=span>=.4 and speed>(.45 if track.category=='Pedestrian' else .75) and np.linalg.norm(positions[-1]-positions[0])>.7
            state='static' if stationary else 'dynamic' if dynamic else 'uncertain'
            weak_short = not track.locked_id and ((span<.4 and np.median(scores)<.9) or (state=='uncertain' and len(obs)<5 and np.median(scores)<.8))
            if weak_short:
                counts['weak_short_tracks']+=1
            anchored = stationary or (state=='uncertain' and spread<.65+.003*np.median(distance))
            smoothed=np.column_stack([np.repeat(anchor[None],len(times),axis=0),np.zeros((len(times),3))]) if anchored else smooth_rts(times,positions,scores,distance,track.category)
            # Treat heading as an axis: pi-flipped detector boxes share one shape.
            orientations=[];reference=obs[int(np.argmax(weights))].orientation
            for o in obs:
                R=o.orientation.copy()
                if np.dot(R[:,0],reference[:,0])<0:R=R@Rotation.from_euler('z',np.pi).as_matrix()
                orientations.append(R)
            mean=Rotation.from_matrix(np.asarray(orientations)).mean(weights=weights)
            angular_error=(mean.inv()*Rotation.from_matrix(np.asarray(orientations))).magnitude()
            orientation_good=angular_error<np.deg2rad(35)
            if orientation_good.sum()>=2:mean=Rotation.from_matrix(np.asarray(orientations)[orientation_good]).mean(weights=weights[orientation_good])
            yaw_info=None
            if cfg.get('trajectory_yaw_smoothing',False) and not anchored:
                orientations,yaw_info=smooth_track_yaw(times,orientations,smoothed,weights,track.category,dynamic,cfg)
            # Constant orientation for static objects; interpolate the complete
            # measured orientation for moving objects (all 3 axes, not yaw only).
            orientation_path=Slerp(times-times[0],Rotation.from_matrix(np.asarray(orientations))) if len(times)>1 and not anchored else None
            uid=track.locked_id or track.uid;observed={o.frame:o for o in obs};first,last=obs[0].frame,obs[-1].frame
            before=cfg['backfill_frames'] if stationary else min(20,cfg['backfill_frames']) if anchored else min(10,cfg['backfill_frames']) if dynamic else 0
            after=cfg['forward_frames'] if stationary else min(20,cfg['forward_frames']) if anchored else min(10,cfg['forward_frames']) if dynamic else 0
            review=[]
            if state=='uncertain':review.append('motion_uncertain')
            if stationary and track.category=='Pedestrian':review.append('stationary_pedestrian_semantics_need_review')
            if span<.8:review.append('short_track')
            if weak_short:review.append('short_track_requires_strong_lidar_geometry')
            if anchored and not stationary:review.append('static_anchor_hypothesis_motion_unresolved')
            if len(excluded):review.append('dimension_outliers_removed')
            summary=dict(track_id=uid,class_name=track.category,motion_state=state,fixed_size=vec(fixed),first_observed_frame=first,last_observed_frame=last,
                         observations=len(obs),dimension_outliers=len(excluded),global_speed_mps=speed,global_spread_p90_m=spread,weak_short=bool(weak_short),review_reasons=review,world_frame=frames[0].get('world_frame','lidar_scene_map'))
            summaries.append(summary)
            if yaw_info is not None:
                summary['yaw_smoothing']=dict(method=yaw_info['method'],before_p95_deg_s=yaw_info['before_p95_deg_s'],
                    after_p95_deg_s=yaw_info['after_p95_deg_s'],trajectory_used_observations=int(yaw_info['trajectory_used'].sum()),
                    heading_outlier_observations=int(yaw_info['outlier'].sum()))
            for index in range(max(min(by_frame),first-before),min(max(by_frame),last+after)+1):
                if index not in by_frame:continue
                frame=by_frame[index];t=float(frame['timestamp']);o=observed.get(index)
                if o is None and first<index<last and not stationary:
                    k=np.searchsorted([o.frame for o in obs],index)
                    if obs[k].frame-obs[k-1].frame>cfg['max_fill_gap_frames']:continue
                if anchored:position=anchor.copy();velocity=np.zeros(3);Rworld=mean.as_matrix()
                elif t<times[0]:position=smoothed[0,:3]+smoothed[0,3:]*(t-times[0]);velocity=smoothed[0,3:];Rworld=orientations[0]
                elif t>times[-1]:position=smoothed[-1,:3]+smoothed[-1,3:]*(t-times[-1]);velocity=smoothed[-1,3:];Rworld=orientations[-1]
                else:
                    position=np.array([np.interp(t,times,smoothed[:,k]) for k in range(3)]);velocity=np.array([np.interp(t,times,smoothed[:,k]) for k in range(3,6)])
                    Rworld=orientation_path([t-times[0]]).as_matrix()[0] if orientation_path is not None else mean.as_matrix()
                local=inverse[index][:3,:3]@position+inverse[index][:3,3]
                if np.linalg.norm(local)>cfg['max_range_m'] or np.linalg.norm(local[:2])<2.5:continue
                rpy=Rotation.from_matrix(inverse[index][:3,:3]@Rworld).as_euler('xyz')
                stage='detected' if o else 'interpolated' if first<index<last else 'predicted'
                origin='measurement' if o else 'gap_fill' if stage=='interpolated' else 'backfill' if index<first else 'forward_fill'
                confidence=float(np.median(scores)) if not o else float(o.box['score'])
                row=dict(id=o.box['id'] if o else f'{uid}-fill-{index:06d}',class_name=track.category,score=confidence,center=vec(local),size=vec(fixed),
                         roll=float(rpy[0]),pitch=float(rpy[1]),yaw=float(rpy[2]),source_model='LiDAR-only Offline v1',coord_frame='lidar',track_id=uid,source_stage=stage,
                         motion_state=state,world_center=vec(position),world_velocity=vec(velocity) if state!='uncertain' else None,world_rotation_xyzw=Rotation.from_matrix(Rworld).as_quat().tolist(),world_frame=summary['world_frame'],
                         tracking=dict(origin=origin,detector_box_id=o.box['id'] if o else None,source_detection_score=float(o.box['score']) if o else None,
                                       score_is_detection=bool(o),fixed_dimensions=True,observations=len(obs),review_reasons=list(review),review_status='automatic_unreviewed'))
                candidates[index].append(row)
                if yaw_info is not None:row['tracking']['yaw_smoothing']=yaw_metadata(yaw_info,t)
        tick(len(frames)*.42,frames[0]['frame_index'])
        def validate(frame):
            check()
            index=frame['frame_index'];rows=candidates[index];out=[];reject=[]
            if not rows:return index,out,reject
            points=None;tree=None
            if support_provider is None and frame.get('point_cloud_path'):
                path=Path(frame['point_cloud_path'])
                if not path.is_file():raise ValueError(f'Missing point evidence for frame {index}: {path}')
                points=np.asarray(np.load(path,allow_pickle=False))[:,:3];points=points[np.isfinite(points).all(axis=1)];tree=cKDTree(points)
            for row in rows:
                if support_provider is not None:evidence=support_provider(frame,row)
                elif tree is not None:
                    center=xyz(row['center']);dims=xyz(row['size']);R=rotation(row)
                    ids=tree.query_ball_point(center,float(np.linalg.norm(dims)/2+.15));near=points[ids]
                    inside=(np.abs((near-center)@R)<=dims/2+.10).all(axis=1);cloud=near[inside]
                    evidence=dict(points=int(inside.sum()),extent=np.ptp(cloud,axis=0).tolist() if len(cloud)>1 else [0.,0.,0.],
                                  extent_box=np.ptp((cloud-center)@R,axis=0).tolist() if len(cloud)>1 else [0.,0.,0.])
                elif cfg['require_point_support']:raise ValueError(f'LiDAR evidence is required, frame {index} has no point_cloud_path')
                else:evidence=dict(points=100,extent=[1.,1.,1.],unverified=True)
                count=int(evidence['points']);rng=np.linalg.norm(xyz(row['center']));minimum=(8 if row['class_name']=='Vehicle' else 5) if rng<35 else (4 if row['class_name']=='Vehicle' else 3)
                if row['source_stage']=='detected':minimum=max(2,minimum//2)
                if count<minimum:
                    reject.append(dict(frame_index=index,id=row['id'],track_id=row['track_id'],reason='insufficient_lidar_support',origin=row['tracking']['origin'],points=count));continue
                if row['source_stage']!='detected' and row['class_name']=='Vehicle' and max(evidence.get('extent',[1,1,1]))<.45:
                    reject.append(dict(frame_index=index,id=row['id'],track_id=row['track_id'],reason='compact_returns_not_vehicle_extent'));continue
                extent=evidence.get('extent_box',evidence.get('extent',[1,1,1]))
                if row['source_stage']!='detected' and (extent[2]<(.35 if row['class_name']=='Vehicle' else .45) or max(extent[:2])<(.5 if row['class_name']=='Vehicle' else .15)):
                    reject.append(dict(frame_index=index,id=row['id'],track_id=row['track_id'],reason='insufficient_3d_surface_coverage'));continue
                row['tracking']['point_support']=evidence
                if frame.get('pose_review_required'):row['tracking']['review_reasons'].append('pose_registration_review')
                out.append(row)
            return index,out,reject
        accepted={}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for k,(index,rows,reject) in enumerate(pool.map(validate,frames)):
                accepted[index]=rows;rejections.extend(reject)
                if k%20==0:tick(len(frames)*(.45+.5*k/max(1,len(frames))),index)
        # LiDAR support is checked on real observations as well. Tracks supported
        # only by invented boxes cannot survive confirmation.
        actual=Counter(row['track_id'] for rows in accepted.values() for row in rows if row['source_stage']=='detected')
        kept={s['track_id'] for s in summaries if actual[s['track_id']]>=cfg['min_hits'] or any(t.locked_id==s['track_id'] for t in tracks)}
        # A short/weak but dense true vehicle must survive; a sparse three-frame
        # artefact must not gain a confirmed identity just from interpolation.
        strong=Counter()
        for rows in accepted.values():
            for row in rows:
                if row['source_stage']!='detected':continue
                threshold=20 if row['class_name']=='Vehicle' else 10
                if np.linalg.norm(xyz(row['center']))>35:threshold=max(5,threshold//2)
                extent=row['tracking']['point_support'].get('extent_box',row['tracking']['point_support'].get('extent',[1,1,1]))
                if row['tracking']['point_support']['points']>=threshold and extent[2]>.35 and max(extent[:2])>(.5 if row['class_name']=='Vehicle' else .15):strong[row['track_id']]+=1
        for summary in summaries:
            if summary['weak_short'] and strong[summary['track_id']]<cfg['min_hits']:
                kept.discard(summary['track_id']);counts['weak_short_without_geometry_rejected']+=1
        results=[]
        for frame in frames:
            rows=[r for r in accepted[frame['frame_index']] if r['track_id'] in kept]
            # One object per track per frame; suppress duplicate synthetic boxes
            # rather than drawing two tracks on the same physical return cluster.
            ordered=sorted(rows,key=lambda r:(r['source_stage']!='detected',-r['score']));final=[]
            for row in ordered:
                duplicate=any(row['class_name']==a['class_name'] and np.linalg.norm(xyz(row['center'])-xyz(a['center']))<(.65 if row['class_name']=='Vehicle' else .22)
                              and oriented_iou(xyz(row['center']),rotation(row),xyz(row['size']),xyz(a['center']),rotation(a),xyz(a['size']))>.35 for a in final)
                if duplicate:rejections.append(dict(frame_index=frame['frame_index'],id=row['id'],reason='duplicate_track_geometry'));continue
                final.append(row);counts['output_'+row['source_stage']]+=1;counts['origin_'+row['tracking']['origin']]+=1
            results.append(dict(frame_index=frame['frame_index'],annotations=final))
        summaries=[s for s in summaries if s['track_id'] in kept];track_counts=Counter(r['track_id'] for f in results for r in f['annotations'])
        summaries=[dict(s,output_boxes=track_counts[s['track_id']],supported_observations=actual[s['track_id']]) for s in summaries if track_counts[s['track_id']]]
        self.report=dict(method='lidar_only',algorithm='CamLabel3D-derived offline map association + robust track size + 3D RTS + point-supported backfill',
                         config=cfg,frames=len(frames),counts=dict(counts),tracks=summaries,rejections=rejections,
                         motion_counts=dict(Counter(s['motion_state'] for s in summaries)),review_status='automatic_unreviewed',camera_used=False,radar_used=False)
        tick(len(frames),frames[-1]['frame_index']);return results,self.report
