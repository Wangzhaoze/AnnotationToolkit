"""Camera-assisted *review evidence*, not ground-truth validation.

Uses the exposure-specific LiDAR->camera transform, exact instance masks and
depth-tested LiDAR returns. Camera non-detection alone never proves a false box.
"""
from __future__ import annotations
import base64,hashlib,json,zlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])/2
def xyz(v):return np.array([v[k] for k in 'xyz'],dtype=float)
def vec(v):return dict(zip('xyz',map(float,v)))
def rotation(b):return Rotation.from_euler('xyz',[b.get('roll',0),b.get('pitch',0),b.get('yaw',0)]).as_matrix()
def canonical(name):return {'vehicle':'car','pedestrian':'person','cyclist':'bicycle','motorbike':'motorcycle'}.get(str(name).lower(),str(name).lower())
def family(name):return 'vehicle' if canonical(name) in ('car','van','truck','bus') else 'cycle' if canonical(name) in ('bicycle','motorcycle') else canonical(name)
def fingerprint(b):
    values={k:b.get(k) for k in ('id','track_id','class_name','score','source_stage')}
    values.update(center=[float(x) for x in xyz(b['center'])],size=[float(x) for x in xyz(b['size'])],rpy=[float(b.get(k,0)) for k in ('roll','pitch','yaw')])
    return hashlib.sha256(json.dumps(values,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def decode_mask(annotation):
    e=annotation['inference'];shape=e['mask_shape'];packed=np.frombuffer(zlib.decompress(base64.b64decode(e['mask_data'])),np.uint8)
    return np.unpackbits(packed)[:int(np.prod(shape))].reshape(shape).astype(bool)
def bbox_iou(a,b):
    a=np.array(a);b=np.array(b);inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return float(inter/max(1e-9,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))

class FrameReview:
    def __init__(self,points,cal,segmentation,config):
        self.cfg=config;self.points=np.asarray(points)[:,:3];self.tree=cKDTree(self.points);self.cal=cal
        self.w,self.h=segmentation.get('image_size') or [1936,1216]
        T=np.array(cal['camera_rgb_lidar_to_camera']);self.T=T;intr=cal['camera_rgb_intrinsics'];self.K=np.array(intr['K'] if isinstance(intr,dict) else intr)
        pc=self.points@T[:3,:3].T+T[:3,3];q=pc@self.K.T;self.depth=pc[:,2];self.uv=q[:,:2]/np.maximum(q[:,2,None],1e-9)
        self.in_image=(self.depth>.2)&(self.uv[:,0]>=0)&(self.uv[:,0]<self.w)&(self.uv[:,1]>=0)&(self.uv[:,1]<self.h)
        self.pixel=np.clip(self.uv,[0,0],[self.w-1,self.h-1]).astype(np.int32)
        self.visible=np.zeros(len(pc),bool);ids=np.flatnonzero(self.in_image);grid=6;gw=(self.w+grid-1)//grid;gh=(self.h+grid-1)//grid
        cells=(self.pixel[ids,1]//grid)*gw+self.pixel[ids,0]//grid;z=np.full(gw*gh,np.inf);np.minimum.at(z,cells,self.depth[ids])
        self.visible[ids]=self.depth[ids]<=z[cells]+.45+.015*self.depth[ids]
        self.objects=[]
        for a in segmentation.get('annotations',[]):
            mask=decode_mask(a)
            if mask.shape!=(self.h,self.w):raise ValueError('Mask/calibration image dimensions differ')
            mids=ids[self.visible[ids]&mask[self.pixel[ids,1],self.pixel[ids,0]]]
            if len(mids):
                near=float(np.quantile(self.depth[mids],.2));tol=max(1.,near*.08);mids=mids[abs(self.depth[mids]-near)<=tol]
            obj=dict(id=a['id'],class_name=canonical(a['class_name']),score=float(a['score']),bbox=[a['bbox_2d'][k] for k in ('x1','y1','x2','y2')],
                mask=mask,point_ids=np.sort(mids),mask_pixels=int(mask.sum()),source_model=a['source_model'])
            self.objects.append(obj)
        self.raw_objects=[dict(o) for o in self.objects]
        # KITTI Cyclist / nuScenes motorcycle boxes include the rider. SAM3
        # often segments the rider separately; an unpaired bicycle mask alone
        # cannot diagnose the full 3D object's vertical extent.
        for obj in self.objects:
            if obj['class_name'] not in ('bicycle','motorcycle'):continue
            b=np.array(obj['bbox']);riders=[]
            for person in self.raw_objects:
                if person['class_name']!='person' or person['score']<.75 or not len(person['point_ids']) or not len(obj['point_ids']):continue
                p=np.array(person['bbox']);horizontal=max(0,min(b[2],p[2])-max(b[0],p[0]))/max(1,min(b[2]-b[0],p[2]-p[0]))
                z=float(np.median(self.depth[obj['point_ids']]));pz=float(np.median(self.depth[person['point_ids']]))
                if horizontal>=.5 and p[1]<b[1] and p[3]>=b[1] and p[3]<=b[3]+.25*(b[3]-b[1]) and abs(z-pz)<=max(1.,.08*z):riders.append(person)
            if riders:
                rider=max(riders,key=lambda x:x['score']);obj['mask']=obj['mask']|rider['mask'];obj['point_ids']=np.union1d(obj['point_ids'],rider['point_ids'])
                obj['bbox']=[min(b[0],rider['bbox'][0]),min(b[1],rider['bbox'][1]),max(b[2],rider['bbox'][2]),max(b[3],rider['bbox'][3])]
                obj['mask_pixels']=int(obj['mask'].sum());obj['rider_instance_id']=rider['id'];obj['mask_definition']='cycle_plus_depth_consistent_rider'

    def inside_ids(self,b):
        c=xyz(b['center']);half=xyz(b['size'])/2;ids=np.asarray(self.tree.query_ball_point(c,float(np.linalg.norm(half)+.2)),dtype=int)
        local=(self.points[ids]-c)@rotation(b);inside=(abs(local)<=half+.1).all(axis=1);ids=ids[inside];local=local[inside]
        return ids,local

    def projected_bbox(self,b):
        p=(SIGNS*xyz(b['size']))@rotation(b).T+xyz(b['center']);cp=p@self.T[:3,:3].T+self.T[:3,3]
        if min(cp[:,2])<=.2:return None
        q=cp@self.K.T;uv=q[:,:2]/q[:,2,None];return np.r_[uv.min(axis=0),uv.max(axis=0)]

    def evaluate_box(self,b):
        kind=canonical(b['class_name']);ids,local=self.inside_ids(b);vis=ids[self.visible[ids]]
        # Exclude the bottom 12 cm of a box to reduce road contacts, explicitly counted.
        nonground=ids[local[:,2]>-float(b['size']['z'])/2+.12];vis=nonground[self.visible[nonground]]
        bbox=self.projected_bbox(b);distance=float(np.linalg.norm(xyz(b['center'])));reasons=[];metrics=dict(distance_m=distance,points_in_3dbox=len(ids),
            visible_nonground_points=len(vis),points_in_image=int(self.in_image[ids].sum()),point_denominator='visible, depth-tested 3D-box returns excluding bottom 0.12m',
            calibration='exposure_specific_v4_lidar_to_camera',camera_absence_proves_false=False)
        margin=self.cfg.get('fov_margin_px',24)
        if bbox is None:reasons.append('near_plane_or_behind_camera')
        else:
            metrics['projected_bbox']=bbox.tolist();metrics['projected_area_px']=float(np.prod(bbox[2:]-bbox[:2]))
            if bbox[0]<margin or bbox[1]<margin or bbox[2]>self.w-margin or bbox[3]>self.h-margin:reasons.append('outside_good_camera_fov')
            if metrics['projected_area_px']<self.cfg.get('min_projected_area_px',400):reasons.append('image_target_too_small')
        if not self.cfg.get('min_review_distance_m',4)<=distance<=self.cfg.get('max_review_distance_m',45):reasons.append('range_not_reliable')
        if len(vis)<self.cfg.get('min_visible_points',8):reasons.append('insufficient_visible_lidar_points')
        if len(vis)<.25*max(1,int(self.in_image[ids].sum())):reasons.append('likely_occluded_or_depth_sparse')
        matches=[]
        for o in self.objects:
            hits=int(o['mask'][self.pixel[vis,1],self.pixel[vis,0]].sum()) if len(vis) else 0
            shared=len(np.intersect1d(vis,o['point_ids'],assume_unique=True));precision=hits/max(1,len(vis));recall=shared/max(1,len(o['point_ids']))
            iou=bbox_iou(bbox,o['bbox']) if bbox is not None else 0
            rank=.55*precision+.2*recall+.25*iou
            matches.append(dict(instance_id=o['id'],class_name=o['class_name'],score=o['score'],point_in_instance_mask_ratio=precision,
                point_in_instance_bbox_ratio=float(((self.uv[vis,0]>=o['bbox'][0])&(self.uv[vis,0]<=o['bbox'][2])&(self.uv[vis,1]>=o['bbox'][1])&(self.uv[vis,1]<=o['bbox'][3])).mean()) if len(vis) else 0,
                mask_point_coverage=recall,mask_point_count=len(o['point_ids']),mask_hits=hits,shared_depth_points=shared,image_bbox_iou=iou,bbox=o['bbox'],rank=rank,
                mask_definition=o.get('mask_definition','single_instance'),rider_instance_id=o.get('rider_instance_id')))
        compatible=[m for m in matches if family(m['class_name'])==family(kind)];best=max(compatible,key=lambda m:m['rank'],default=None)
        same=max((m for m in compatible if m['class_name']==kind),key=lambda m:m['rank'],default=None)
        any_best=max(matches,key=lambda m:m['rank'],default=None);category='uncertain';types=[];recommend='inspect'
        good_view=not reasons
        if good_view and best:
            p=best['point_in_instance_mask_ratio'];r=best['mask_point_coverage'];s=best['score']
            if best['class_name']!=kind and s>=.8 and p>=.65 and (same is None or same['point_in_instance_mask_ratio']<.3 or best['score']>same['score']+.12):
                category='problem';types.append('class_mismatch');recommend='correct_class_or_extent'
            elif same and same['score']>=self.cfg.get('strong_camera_score',.75) and same['point_in_instance_mask_ratio']>=self.cfg.get('supported_mask_ratio',.65) and same['mask_point_coverage']>=self.cfg.get('supported_mask_recall',.4):
                category='supported';types.append('camera_supported')
            elif s>=.8 and len(vis)>=20 and p<.35 and r>=.8 and (kind not in ('bicycle','motorcycle') or best.get('rider_instance_id')):
                category='problem';types.append('oversized_box');recommend='correct_box'
            elif s>=.8 and p>=.75 and r<.35 and best['mask_point_count']>=20:
                category='problem';types.append('undersized_box');recommend='correct_box'
            elif s>=.85 and p<=.15 and best['image_bbox_iou']>=.25 and (kind not in ('bicycle','motorcycle') or best.get('rider_instance_id')):
                category='problem';types.append('box_mask_misalignment');recommend='inspect_delete_or_correct'
            else:reasons.append('camera_geometry_or_class_evidence_inconclusive')
        elif good_view:reasons.append('camera_no_matching_instance')
        if good_view and category=='uncertain' and any_best and any_best['score']>=.85 and any_best['point_in_instance_mask_ratio']>=.7 and (best is None or best['point_in_instance_mask_ratio']<.1):
            category='problem';types.append('cross_family_semantic_conflict');best=any_best;recommend='inspect_class_or_false_positive'
        if good_view and category=='uncertain' and len(vis)>=20 and len(local)>1 and np.ptp(local[:,2])<.25 and b['size']['z']>1 and (best is None or best['point_in_instance_mask_ratio']<.1):
            category='problem';types.append('ground_like_false_positive');recommend='inspect_delete_or_correct'
        if category=='supported':reasons.append('strong_same_class_mask_and_lidar_agreement')
        if not types:types=['unobservable' if not good_view else 'inconclusive']
        metrics.update(good_view=good_view,visibility_fraction=len(vis)/max(1,int(self.in_image[ids].sum())))
        if best:metrics.update({k:v for k,v in best.items() if k not in ('rank','bbox')})
        return dict(annotation_id=b['id'],track_id=b.get('track_id'),class_name=kind,category=category,severity='high' if category=='problem' else 'info',
            issue_types=types,reasons=reasons,recommended_action=recommend,metrics=metrics,matched_instance=best,annotation_hash=fingerprint(b),
            annotation=b,review_status='pending',evidence_independence='van subtype shares the earlier camera semantic family' if kind=='van' else 'separate_camera_modality')

    def missing_candidates(self,boxes,T_map):
        inside=[set(self.inside_ids(b)[0].tolist()) for b in boxes];covered=set().union(*inside) if inside else set();accepted=[]
        for o in sorted(self.objects,key=lambda r:(not bool(r.get('rider_instance_id')),-r['score'])):
            if o['score']<self.cfg.get('missing_camera_score',.8):continue
            b=o['bbox'];margin=self.cfg.get('fov_margin_px',24)
            if min(b[0],b[1])<margin or b[2]>self.w-margin or b[3]>self.h-margin or (b[2]-b[0])*(b[3]-b[1])<400:continue
            ids=o['point_ids'];minimum=4 if o['class_name']=='person' else 8
            if len(ids)<minimum:continue
            pts=self.points[ids];center=np.median(pts,axis=0);distance=float(np.linalg.norm(center))
            if not self.cfg.get('min_review_distance_m',4)<=distance<=self.cfg.get('max_review_distance_m',45):continue
            coverage=max((len(s.intersection(ids))/len(ids) for s in inside),default=0);union_coverage=len(covered.intersection(ids))/len(ids)
            if coverage>=.2 or union_coverage>=.35:continue
            # Same visible object may be returned for car + van + truck prompts.
            if any(len(np.intersect1d(ids,a['_ids']))/min(len(ids),len(a['_ids']))>.6 for a in accepted):continue
            lo=np.quantile(pts,.05,axis=0);hi=np.quantile(pts,.95,axis=0)
            if hi[2]-lo[2]<.35 or max((hi-lo)[:2])<.2:continue
            dims=np.maximum(hi-lo+.2,[.4,.4,.7]);center=(hi+lo)/2
            if max(dims)>20 or dims[2]>5:continue
            c=vec(center);hint=dict(class_name=o['class_name'],center=c,size=vec(dims),yaw=0.,roll=0.,pitch=0.,estimated=True,needs_manual_adjustment=True)
            nearby=sorted([dict(track_id=x.get('track_id'),annotation_id=x['id'],distance_m=float(np.linalg.norm(center-xyz(x['center'])))) for x in boxes],key=lambda x:x['distance_m'])[:3]
            accepted.append(dict(annotation_id=None,track_id=None,class_name=o['class_name'],category='problem',severity='high',issue_types=['missing_3d_candidate'],
                reasons=['strong_camera_instance_with_lidar_depth_but_no_3d_box_coverage'],recommended_action='create_or_correct_box',metrics=dict(distance_m=distance,
                camera_score=o['score'],instance_lidar_points=len(ids),max_existing_box_coverage=coverage,union_existing_box_coverage=union_coverage,visible_cluster_extent=(hi-lo).tolist(),good_view=True),matched_instance={k:v for k,v in o.items() if k not in ('mask','point_ids')},
                candidate_box=hint,candidate_world_center=vec(T_map[:3,:3]@center+T_map[:3,3]),nearby_tracks=nearby,
                review_status='pending',_ids=ids))
        for a in accepted:a.pop('_ids',None)
        return accepted
