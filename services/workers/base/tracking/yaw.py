"""Conservative heading-axis smoothing in the full 3D fixed map.

Only heading changes: world tilt is retained, and later local SE3 conversion is
unchanged. Heading is an axis (modulo pi), not an inferred front/back direction.
"""
import numpy as np
from scipy.spatial.transform import Rotation

def axis_delta(a):return (a+np.pi/2)%np.pi-np.pi/2

def smooth_track_yaw(times,orientations,states,weights,category,dynamic,config):
    original=np.array([np.arctan2(r[1,0],r[0,0]) for r in orientations]);base=np.unwrap(original*2)/2
    if not dynamic or len(times)<5:return orientations,None
    times=np.asarray(times);weights=np.asarray(weights);filtered=base.copy()
    radius=float(config.get('yaw_window_seconds',.5));trajectory_weight=float(config.get('yaw_trajectory_weight',.35))
    for i,t in enumerate(times):
        keep=abs(times-t)<=radius
        local=base[keep];w=weights[keep]*np.exp(-.5*((times[keep]-t)/max(radius*.5,.05))**2)
        # Circular axis residuals reject isolated detector heading jumps.
        middle=np.median(local);residual=abs(axis_delta(local-middle));w*=np.minimum(1,np.deg2rad(12)/np.maximum(residual,1e-6))
        filtered[i]=base[i]+float(np.angle(np.sum(w*np.exp(2j*(local-base[i]))))/2)
    velocity=np.asarray(states)[:,3:5];speed=np.linalg.norm(velocity,axis=1);tangent=np.arctan2(velocity[:,1],velocity[:,0]);used=np.zeros(len(times),bool)
    if category in ('Vehicle','Bicycle'):
        disagreement=axis_delta(tangent-filtered)
        # Sideways motion / low speed does not establish an object's body yaw.
        used=(speed>=1.)&(abs(disagreement)<=np.deg2rad(40))
        adjustment=np.clip(disagreement,-np.deg2rad(15),np.deg2rad(15))*trajectory_weight
        filtered+=np.where(used,adjustment,0)
    # Limit ordinary changes. Large isolated spikes receive explicit review tags.
    delta=axis_delta(filtered-base);outlier=abs(delta)>np.deg2rad(30)
    delta=np.clip(delta,-np.deg2rad(25),np.deg2rad(25))
    corrected=[Rotation.from_euler('z',float(d)).as_matrix()@r for d,r in zip(delta,orientations)]
    def rate(y):return np.rad2deg(abs(axis_delta(np.diff(y)))/np.maximum(.001,np.diff(times)))
    info=dict(method='weighted_heading_axis_window_and_gated_3d_rts_tangent',times=times,raw_yaw=base,delta=delta,
              trajectory_used=used,outlier=outlier,window_seconds=radius,trajectory_weight=trajectory_weight,
              before_p95_deg_s=float(np.quantile(rate(base),.95)),after_p95_deg_s=float(np.quantile(rate(base+delta),.95)))
    return corrected,info

def yaw_metadata(info,t):
    if info is None:return None
    nearest=int(np.argmin(abs(info['times']-t)))
    return dict(method=info['method'],window_seconds=info['window_seconds'],trajectory_weight=info['trajectory_weight'],
        raw_world_yaw_rad=float(np.interp(t,info['times'],info['raw_yaw'])),
        delta_world_yaw_deg=float(np.rad2deg(np.interp(t,info['times'],info['delta']))),
        trajectory_tangent_used=bool(info['trajectory_used'][nearest]),heading_outlier_review=bool(info['outlier'][nearest]),
        tilt_preserved=True,front_back_direction_inferred=False)
