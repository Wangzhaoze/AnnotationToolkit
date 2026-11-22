"""Audit official RaDelft navigation; no trajectory or clock correction is deployed.

GNSS/INS streams are internally related, and LiDAR ICP is not ground truth.
The fresh registration audit uses v4 deskewed clouds, with cached scan registration
only as initialization. Its sampling/selection and all exclusions are retained.
"""
from pathlib import Path
import sys,json,collections,time,csv
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'services/api'))
from app.adapters.radelft_alignment import RaDelftAlignment

ROS=Path('D:/Datasets/RaDelft/Scene6/rosDS')
OUT=ROOT/'reports/radelft_scene6_v4/odometry_audit'


def stats(a):
    a=np.asarray(a,dtype=float);a=a[np.isfinite(a)]
    if not len(a):return {'count':0}
    return dict(count=len(a),mean=float(a.mean()),median=float(np.median(a)),p90=float(np.quantile(a,.9)),p95=float(np.quantile(a,.95)),max=float(a.max()),min=float(a.min()))


def messages(name):return json.loads((ROS/f'{name}.topic.json').read_text(encoding='utf-8'))['messages']


def stream(name):
    rows=messages(name);ts=np.array([m['_timestamp_ns'] for m in rows],dtype=np.int64);dt=np.diff(ts)/1e9
    summary=dict(samples=len(rows),duration_s=(int(ts[-1])-int(ts[0]))/1e9,nonpositive_steps=int((dt<=0).sum()),
        median_hz=1/float(np.median(dt[dt>0])),interval_ms=stats(dt*1000),gaps_over_30ms=int((dt>.03).sum()),gaps_over_100ms=int((dt>.1).sum()))
    return rows,ts,summary


def intervals(times,labels):
    changes=np.r_[0,np.flatnonzero(np.array(labels)[1:]!=np.array(labels)[:-1])+1,len(labels)];out=[]
    for a,b in zip(changes[:-1],changes[1:]):out.append(dict(label=labels[a],start_ns=int(times[a]),end_ns=int(times[b-1]),duration_s=(int(times[b-1])-int(times[a]))/1e9,samples=int(b-a)))
    return out


def rz(a):
    c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


def icp(source,target,initial):
    def cloud(p):
        r=np.linalg.norm(p[:,:2],axis=1);p=p[(r>3)&(r<50)&(p[:,2]>-4)&(p[:,2]<5)]
        _,ids=np.unique(np.floor(p/.4).astype(np.int64),axis=0,return_index=True)
        return p[np.sort(ids)].astype(float)
    src,dst=cloud(source),cloud(target);tree=cKDTree(dst);_,neighbors=tree.query(dst,k=16,workers=1)
    local=dst[neighbors];local-=local.mean(axis=1,keepdims=True);cov=np.einsum('nki,nkj->nij',local,local)
    eigen,vec=np.linalg.eigh(cov);normal=vec[:,:,0];planar=eigen[:,0]/np.maximum(eigen.sum(axis=1),1e-9)<.08
    T=initial.copy()
    for it in range(25):
        q=src@T[:3,:3].T+T[:3,3];distance,indices=tree.query(q,workers=1);mask=(distance<(1.5 if it<6 else .7))&planar[indices]
        if mask.sum()<100:raise ValueError('Insufficient static planar correspondences')
        a=q[mask];b=dst[indices[mask]];n=normal[indices[mask]];res=np.einsum('ij,ij->i',a-b,n)
        weight=np.sqrt(np.minimum(1,.12/np.maximum(abs(res),1e-9)))
        jac=np.column_stack([np.cross(a,n),n]);step=np.linalg.lstsq(jac*weight[:,None],-res*weight,rcond=None)[0]
        delta=np.eye(4);delta[:3,:3]=Rotation.from_rotvec(step[:3]).as_matrix();delta[:3,3]=step[3:];T=delta@T
        if np.linalg.norm(step[:3])<1e-5 and np.linalg.norm(step[3:])<1e-4:break
    q=src@T[:3,:3].T+T[:3,3];distance,indices=tree.query(q,workers=1);mask=(distance<.7)&planar[indices]
    res=np.einsum('ij,ij->i',q[mask]-dst[indices[mask]],normal[indices[mask]])
    return T,dict(fitness=float(np.mean(distance<.7)),plane_rms_m=float(np.sqrt(np.mean(res*res))),source_points=len(src),iterations=it+1)


def main():
    OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();summary={'scope':'Scene6, official navigation quality audit, no surveyed truth or correction deployed','streams':{}}
    odom,ot,summary['streams']['gps_odom']=stream('gps_odom');origin=int(ot[0]);os=(ot-origin)/1e9
    summary['serialization']=dict(odom_rows_with_string_covariance=sum(any(isinstance(v,str) for v in m['pose']['covariance']) for m in odom),
        odom_rows_with_string_yaw_rate=sum(isinstance(m['twist']['twist']['angular']['z'],str) for m in odom),
        handling='Explicit float parsing; string serialization is not itself a nonfinite measurement. Raw files are unchanged.')
    p=np.array([[m['pose']['pose']['position'][k] for k in 'xyz'] for m in odom],dtype=float);q=np.array([[m['pose']['pose']['orientation'][k] for k in 'xyzw'] for m in odom],dtype=float)
    angles=Rotation.from_quat(q).as_euler('xyz');yaw=np.unwrap(angles[:,2]);vbody=np.array([[m['twist']['twist']['linear'][k] for k in 'xyz'] for m in odom],dtype=float)
    speed=np.linalg.norm(vbody[:,:2],axis=1);yawrate=np.array([m['twist']['twist']['angular']['z'] for m in odom],dtype=float)
    cov=np.array([m['pose']['covariance'] for m in odom],dtype=float);world_v=np.einsum('nij,nj->ni',Rotation.from_euler('z',yaw).as_matrix(),vbody)
    pt,ptimes,summary['streams']['gps_pos_type']=stream('gps_pos_type');labels=[m['data'] for m in pt]
    status,stimes,summary['streams']['gps_nav_status']=stream('gps_nav_status')
    summary['navigation_status']=dict(position_type_counts=dict(collections.Counter(labels)),nav_state_counts=dict(collections.Counter(m['data'] for m in status)),
        position_type_intervals=intervals(ptimes,labels),fraction_rtk_integer=float(np.mean(np.array(labels)=='RTK_INTEGER')))
    summary['pose_semantics']=dict(parent_frames=dict(collections.Counter(m['header']['frame_id'] for m in odom)),child_frames=dict(collections.Counter(m['child_frame_id'] for m in odom)),
        z_range_m=[float(p[:,2].min()),float(p[:,2].max())],roll_range_deg=np.rad2deg([angles[:,0].min(),angles[:,0].max()]).tolist(),pitch_range_deg=np.rad2deg([angles[:,1].min(),angles[:,1].max()]).tolist(),
        quaternion_norm_error=stats(abs(np.linalg.norm(q,axis=1)-1)),pose_xy_reported_std_m=stats(np.sqrt(np.maximum(cov[:,[0,7]],0)).ravel()),nonfinite_covariance_entries=int((~np.isfinite(cov)).sum()),nonfinite_yaw_rate_samples=int((~np.isfinite(yawrate)).sum()),
        note='z/roll/pitch are flattened; zero covariance for unprovided DOFs is not proof of exact measurement.')
    # Time-reference domain is exported separately. Never apply its numerical difference as a ROS sensor offset.
    tref,tt,summary['streams']['gps_time_ref']=stream('gps_time_ref')
    utc=np.array([int(m['time_ref']['secs'])*10**9+int(m['time_ref']['nsecs']) for m in tref],dtype=np.int64)
    summary['time_domains']=dict(header_minus_gps_reference_s=stats((tt-utc)/1e9),action='Not applied to ROS odometry/LiDAR headers; test relative motion alignment separately.')
    fix,ft,summary['streams']['gps_fix']=stream('gps_fix');summary['gps_fix']=dict(status_counts=dict(collections.Counter(str(m['status']['status']) for m in fix)),
        altitude_m=stats([m['altitude'] for m in fix]),reported_horizontal_std_m=stats([np.sqrt(max(float(m['position_covariance'][j]),0)) for m in fix for j in (0,4)]))
    imu,it,summary['streams']['imu_data']=stream('imu_data');ia=np.array([[m['orientation'][k] for k in 'xyzw'] for m in imu],dtype=float);irpy=Rotation.from_quat(ia).as_euler('xyz');gyroz=np.array([m['angular_velocity']['z'] for m in imu],dtype=float)
    summary['imu']=dict(coverage_delay_from_odom_s=(int(it[0])-origin)/1e9,roll_deg=stats(np.rad2deg(irpy[:,0])),pitch_deg=stats(np.rad2deg(irpy[:,1])),
        quaternion_norm_error=stats(abs(np.linalg.norm(ia,axis=1)-1)))
    vel,vt,summary['streams']['gps_vel']=stream('gps_vel');gv=np.array([[m['twist']['twist']['linear'][k] for k in 'xyz'] for m in vel])
    # Fixed one-second differences suppress 100Hz differentiation noise.
    sec=np.arange(os[0]+.5,os[-1]-.5,.1)
    interp=lambda values,t:np.column_stack([np.interp(t,os,values[:,k]) for k in range(values.shape[1])])
    finite_velocity=interp(p,sec+.5)-interp(p,sec-.5);derived_speed=np.linalg.norm(finite_velocity[:,:2],axis=1)
    s=np.interp(sec,os,speed);pred_world=interp(world_v,sec)
    course=np.arctan2(finite_velocity[:,1],finite_velocity[:,0]);heading=np.interp(sec,os,yaw);moving=s>2
    wrap=lambda a:np.arctan2(np.sin(a),np.cos(a))
    summary['internal_consistency']=dict(travelled_xy_m=float(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum()),speed_mps=stats(speed),
        one_second_position_vs_twist_speed_abs_mps=stats(abs(derived_speed-s)),
        world_velocity_vector_difference_mps=stats(np.linalg.norm(finite_velocity[:,:2]-pred_world[:,:2],axis=1)),
        moving_course_minus_heading_deg=stats(abs(np.rad2deg(wrap(course[moving]-heading[moving])))),
        imu_vs_odom_yaw_rate_difference_deg_s=stats(abs(np.rad2deg(gyroz-np.interp((it-origin)/1e9,os,yawrate)))),
        independence='Position, velocity, IMU and GNSS fix can share the same navigation solution; these are internal checks, not independent accuracy.')
    files=sorted((ROS/'rslidar_points').glob('*.npy'));alignment=RaDelftAlignment(ROOT/'services/datasets/radelft/calibration/Scene6/calibration.json',files,ROS)
    times=alignment.timestamps;motions=alignment.motions;mid=((times[:-1]-origin)+(times[1:]-origin))/2e9;dt=np.diff(times)/1e9
    lidar_speed=np.linalg.norm(motions[:,:3,3],axis=1)/dt
    wide=np.arange(-20,20.001,.25);fine=np.arange(-.2,.2001,.001)
    def lag_cost(lags):
        costs=[]
        for shift in lags:
            valid=(mid+shift>=os[0])&(mid+shift<=os[-1]);expected=np.interp(mid[valid]+shift,os,speed)
            costs.append(float(np.mean(np.minimum(abs(lidar_speed[valid]-expected),2)**2)))
        return np.array(costs)
    wc,fc=lag_cost(wide),lag_cost(fine);raw_phase=(alignment.timing['first_firing_offset_ns']+.5*alignment.timing['scan_duration_ns'])/1e9
    summary['cached_raw_scan_velocity']=dict(source='2792 cached adjacent raw-scan ICP transforms',
        nominal_scan_midpoint_vs_header_s=raw_phase,best_speed_lag_diagnostic_s=float(fine[np.argmin(fc)]),
        coarse_best_s=float(wide[np.argmin(wc)]),speed_difference_at_header_mps=stats(abs(lidar_speed-np.interp(mid,os,speed))),
        speed_difference_at_scan_midpoint_mps=stats(abs(lidar_speed-np.interp(mid+raw_phase,os,speed))),
        limitation='Raw-scan ICP motion represents distributed acquisition, not an independently measured hardware clock. Compare freshly deskewed registration below.')
    # Re-register 0.5s pairs after deskew. Fixed temporal sampling, no outcome-based frame picking.
    pair_path=OUT/'deskewed_icp_pairs.json';pairs=json.loads(pair_path.read_text()) if pair_path.is_file() else []
    existing={r['i'] for r in pairs}
    for i in range(20,len(files)-6,60):
        if i in existing:continue
        j=i+5;seed=np.eye(4)
        for k in range(i,j):seed=motions[k]@seed
        source=alignment.load_points(files[i],i)[:,:3];target=alignment.load_points(files[j],j)[:,:3]
        B,quality=icp(source,target,seed)
        pairs.append(dict(i=i,j=j,t0_s=(int(times[i])-origin)/1e9,t1_s=(int(times[j])-origin)/1e9,B=B.tolist(),**quality))
        pair_path.write_text(json.dumps(pairs,indent=2));print('fresh deskew ICP',len(pairs),'frame',i,flush=True)
    selected=[r for r in pairs if r['fitness']>.7 and r['plane_rms_m']<.18]
    for r in selected:r['split']='train' if ((r['i']//240)%2==0) else 'holdout'
    train=[r for r in selected if r['split']=='train'];hold=[r for r in selected if r['split']=='holdout']
    def residual(params,rows):
        R=Rotation.from_euler('xyz',params[:3],degrees=True).as_matrix();lever=np.r_[params[3:5],0.];shift=params[5] if len(params)>5 else 0.;res=[]
        for r in rows:
            t0,t1=r['t0_s']+shift,r['t1_s']+shift;y0,y1=np.interp([t0,t1],os,yaw)
            positions=interp(p,np.array([t0,t1]));AR=rz(y0-y1);at=rz(-y1)@(positions[0]-positions[1]);B=np.array(r['B'])
            trans=AR@lever+at-R@B[:3,3]-lever
            angle=Rotation.from_matrix((AR@R).T@(R@B[:3,:3])).as_rotvec()
            res.extend(trans[:2]);res.extend(angle*5)
        return np.array(res)
    fits={}
    for name,initial,bounds in [('header_time',[0.,0.,-.8,.1,.3],([-25,-25,-15,-5,-5],[25,25,15,5,5])),
            ('free_time',[0.,0.,-.8,.1,.3,0.],([-25,-25,-15,-5,-5,-.2],[25,25,15,5,5,.2]))]:
        fit=least_squares(lambda x:residual(x,train),initial,bounds=bounds,loss='soft_l1',f_scale=.04,max_nfev=150,diff_step=1e-3)
        entry=dict(parameters_rpy_deg_tx_ty_m_and_optional_dt_s=fit.x.tolist(),success=bool(fit.success),jacobian_singular_values=np.linalg.svd(fit.jac,compute_uv=False).tolist())
        for label,rows in [('train',train),('holdout',hold)]:
            err=residual(fit.x,rows).reshape(-1,5);Rfit=Rotation.from_euler('xyz',fit.x[:3],degrees=True).as_matrix();body_error=(err[:,2:]/5)@Rfit.T
            entry[label]=dict(pairs=len(rows),planar_translation_error_m=stats(np.linalg.norm(err[:,:2],axis=1)),rotation_error_deg=stats(np.linalg.norm(body_error,axis=1)*180/np.pi),
                yaw_component_error_deg=stats(abs(body_error[:,2])*180/np.pi),roll_pitch_component_deg=stats(np.linalg.norm(body_error[:,:2],axis=1)*180/np.pi))
        fits[name]=entry
    summary['fresh_deskewed_registration']=dict(pairs=len(pairs),selected=len(selected),selection='Uniform pairs every6s, span0.5s; fitness>.7, plane RMS<.18m',
        train_frames=[r['i'] for r in train],holdout_frames=[r['i'] for r in hold],fit=fits,
        note='Fits nuisance sensor orientation and XY lever arm for comparison only. Vertical lever arm unobservable and fixed to zero internally as a gauge; no full SE3 extrinsic is exported or deployed.')
    # GPS fix-state intervals at each LiDAR frame, useful future review/tracking masks.
    label_indices=np.clip(np.searchsorted(ptimes,times,side='right')-1,0,len(ptimes)-1)
    quality_labels=np.array(labels)[label_indices]
    odom_indices=np.clip(np.searchsorted(ot,times),0,len(ot)-1)
    yaw_rate_valid=np.isfinite(yawrate[odom_indices]);cov_valid=np.isfinite(cov[odom_indices]).all(axis=1)
    imu_covered=(times>=it[0])&(times<=it[-1]);review=(quality_labels!='RTK_INTEGER')|(~yaw_rate_valid)|(~cov_valid)|(~imu_covered)
    with (OUT/'quality_flags_by_lidar.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.writer(handle);writer.writerow(['frame_index','timestamp_ns','time_from_odom_start_s','position_type','yaw_rate_finite','pose_covariance_finite','imu_covered','review_required'])
        writer.writerows((i,int(t),float((int(t)-origin)/1e9),str(quality_labels[i]),bool(yaw_rate_valid[i]),bool(cov_valid[i]),bool(imu_covered[i]),bool(review[i])) for i,t in enumerate(times))
    summary['quality_review']=dict(frames_flagged=int(review.sum()),total_lidar_frames=len(times),frames_without_imu=int((~imu_covered).sum()),frames_with_nonfinite_yaw_rate=int((~yaw_rate_valid).sum()),
        nonfinite_yaw_rate_intervals=intervals(ot,np.where(np.isfinite(yawrate),'finite','nonfinite').tolist()),action='Review flags, not automatic deletion or replacement of odometry.')
    np.savez_compressed(OUT/'navigation_samples.npz',odom_timestamps_ns=ot,position_utm_m=p,quaternion_xyzw=q,twist_body_mps=vbody,
        imu_timestamps_ns=it,imu_quaternion_xyzw=ia,lidar_timestamps_ns=times,position_type_at_lidar=quality_labels,
        cached_lidar_speed_mps=lidar_speed,diagnostic_relative_header_lag_s=fine,diagnostic_relative_header_cost=fc,
        review_required_at_lidar=review,yaw_rate_finite_at_lidar=yaw_rate_valid,imu_covered_at_lidar=imu_covered)
    summary['lidar_frame_quality_counts']=dict(collections.Counter(quality_labels))
    # Accumulated ICP compared after one global rigid fit; reference is NOT surveyed truth.
    poses=[np.eye(4)]
    for M in motions:poses.append(poses[-1]@np.linalg.inv(M))
    trajectory=np.array([T[:3,3] for T in poses]);nav=interp(p,(times-origin)/1e9);a=trajectory-trajectory.mean(axis=0);b=nav-nav.mean(axis=0)
    U,S,Vt=np.linalg.svd(a.T@b);R=Vt.T@U.T
    if np.linalg.det(R)<0:Vt[-1]*=-1;R=Vt.T@U.T
    aligned=a@R.T+nav.mean(axis=0);shape_error=np.linalg.norm(aligned[:,:2]-nav[:,:2],axis=1)
    summary['trajectory_shape_comparison']=dict(alignment='One global rigid SE3 fit, no scale; evaluated on the same trajectory, descriptive only',
        horizontal_difference_m=stats(shape_error),warning='Both official navigation and accumulated ICP have errors; this is not ATE against ground truth.')
    np.savez_compressed(OUT/'trajectory_comparison.npz',timestamps_ns=times,lidar_accumulated_native=trajectory,lidar_rigid_aligned_utm=aligned,official_utm=nav)
    # Timeline/data quality and motion figures.
    plt.rcParams['font.family']='DejaVu Sans'
    fig,ax=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    ax[0,0].plot(p[:,0]-p[0,0],p[:,1]-p[0,1],label='Official odom',lw=1.5);ax[0,0].plot(aligned[:,0]-p[0,0],aligned[:,1]-p[0,1],label='ICP / rigid aligned',lw=1);ax[0,0].axis('equal');ax[0,0].legend();ax[0,0].set(xlabel='Easting offset [m]',ylabel='Northing offset [m]')
    ax[0,1].plot(os,speed,label='Official speed',lw=1);ax[0,1].plot(mid,lidar_speed,label='Raw-scan ICP speed',lw=.6,alpha=.7);ax[0,1].legend();ax[0,1].set(xlabel='Time [s]',ylabel='Speed [m/s]')
    ax[1,0].plot(os,np.rad2deg(yaw-yaw[0]),lw=1);ax[1,0].set(xlabel='Time [s]',ylabel='Official yaw change [deg]')
    categories={'RTK_INTEGER':2,'DIFF_PSEUDORANGE':1,'NONE':0};ax[1,1].step((ptimes-origin)/1e9,[categories.get(x,-1) for x in labels],where='post');ax[1,1].set(xlabel='Time [s]',yticks=[0,1,2],yticklabels=['NONE','DIFF_PSEUDORANGE','RTK_INTEGER'])
    for a in ax.flat:a.grid(alpha=.2)
    fig.savefig(OUT/'navigation_overview.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    ax[0,0].plot(sec,abs(derived_speed-s));ax[0,0].set(xlabel='Time [s]',ylabel='1s position vs twist speed |error| [m/s]')
    ax[0,1].plot(fine*1000,fc);ax[0,1].axvline(raw_phase*1000,color='orange',ls='--',label='Firing midpoint');ax[0,1].set(xlabel='Navigation sample shift [ms]',ylabel='Capped speed difference MSE');ax[0,1].legend()
    ax[1,0].plot(wide,wc);ax[1,0].set(xlabel='Navigation sample shift [s]',ylabel='Wide clock-domain diagnostic MSE')
    ax[1,1].plot((times-origin)/1e9,shape_error);ax[1,1].set(xlabel='Time [s]',ylabel='Rigid-aligned ICP / navigation XY difference [m]')
    for a in ax.flat:a.grid(alpha=.2)
    fig.savefig(OUT/'consistency_diagnostics.png',dpi=150);plt.close(fig)
    tf=messages('tf');availability=collections.Counter(t['frame_id'] for m in tf for t in m['transforms'] if t.get('tform'))
    summary['tf']=dict(samples=len(tf),reference_headers=dict(collections.Counter(m['header']['frame_id'] for m in tf)),nonempty_links=dict(availability),
        lidar_link_available=bool(availability.get('rslidar')),an_device_link_available=bool(availability.get('an_device')))
    summary['decisions']=['Official odometry is a planar navigation prior, not a full 6DoF LiDAR pose.',
        'Position type has non-RTK and NONE periods despite nav status READY; retain per-frame quality flags.',
        'GPS time_ref domain difference must not be blindly added to sensor header timestamps.',
        'No clock, spatial extrinsic, or odometry correction from this diagnostic is deployed.',
        'Use independent control/reference and validated SE3 alignment before claiming absolute tracking accuracy.']
    summary['elapsed_s']=time.perf_counter()-start;(OUT/'audit.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(OUT/'official_pose_at_lidar.npz',timestamps_ns=times,position_utm_m=nav,
        yaw_rad=np.interp((times-origin)/1e9,os,yaw),position_type=quality_labels,
        is_full_lidar_se3=np.array(False),parent_frame=np.array('utm'),child_frame=np.array('an_device'))
    print(json.dumps({k:summary[k] for k in ['navigation_status','pose_semantics','fresh_deskewed_registration','trajectory_shape_comparison','elapsed_s']},indent=2),flush=True)


if __name__=='__main__':main()
