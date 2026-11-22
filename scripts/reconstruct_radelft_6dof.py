"""Recover an explicit, unflattened GNSS/IMU navigation-device pose candidate.

No zero-height road assumption, inertial double integration, or replacement of
the accepted LiDAR/camera calibration. The AN-to-LiDAR fit is diagnostic only.
"""
from pathlib import Path
import json, csv, sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
ROS=Path('D:/Datasets/RaDelft/Scene6/rosDS')
OUT=ROOT/'reports/radelft_scene6_v4/odometry_6dof_candidate'
sys.path.insert(0,str(ROOT/'services/api'))
from app.adapters.radelft_alignment import RaDelftAlignment


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def stats(values):
    a=np.asarray(values);a=a[np.isfinite(a)]
    return dict(count=len(a),min=float(a.min()),median=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(a.max()))
def vectors(rows,key,axes):return np.array([[float(m[key][k]) for k in axes] for m in rows])


def ecef(llh):
    lat,lon=np.deg2rad(llh[:,:2]).T;h=llh[:,2]
    a=6378137.;e2=6.6943799901413165e-3;N=a/np.sqrt(1-e2*np.sin(lat)**2)
    return np.column_stack(((N+h)*np.cos(lat)*np.cos(lon),(N+h)*np.cos(lat)*np.sin(lon),(N*(1-e2)+h)*np.sin(lat)))


def enu_basis(lat,lon):
    lat,lon=np.deg2rad([lat,lon]);s,c=np.sin,np.cos
    return np.array([[-s(lon),c(lon),0],[-s(lat)*c(lon),-s(lat)*s(lon),c(lat)],[c(lat)*c(lon),c(lat)*s(lon),s(lat)]])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    topics={name:load(ROS/f'{name}.topic.json') for name in ['gps_odom','gps_fix','gps_vel','imu_data','gps_gga','gps_pos_type','gps_time_ref','gps_nav_status']}
    fix=topics['gps_fix']['messages'];imu=topics['imu_data']['messages'];vel=topics['gps_vel']['messages'];odom=topics['gps_odom']['messages']
    origin=int(fix[0]['_timestamp_ns'])
    times=lambda rows:np.array([int(m['_timestamp_ns']) for m in rows],dtype=np.int64)
    ft,it,vt,ot=map(times,[fix,imu,vel,odom]);fs,ins,vs,os=[(t-origin)/1e9 for t in [ft,it,vt,ot]]
    llh=np.array([[float(m[k]) for k in ['latitude','longitude','altitude']] for m in fix]);ref=llh[0];basis=enu_basis(*ref[:2]);position=(ecef(llh)-ecef(ref[None]))@basis.T
    q=vectors(imu,'orientation','xyzw');raw_rotation=Rotation.from_quat(q)
    # The published attitude is interpreted in the local ENU tangent frame.
    # Transport it to the one fixed ENU datum used by all exported translations.
    local_ll=np.column_stack([np.interp(ins,fs,llh[:,k]) for k in [0,1]])
    transport=np.array([basis@enu_basis(*x).T for x in local_ll])
    fixed_rotation=Rotation.from_matrix(transport@raw_rotation.as_matrix());slerp=Slerp(ins,fixed_rotation)
    interpolate=lambda array,s:np.column_stack([np.interp(s,fs,array[:,k]) for k in range(array.shape[1])])
    def poses(s):
        s=np.asarray(s);T=np.repeat(np.eye(4)[None],len(s),axis=0)
        T[:,:3,:3]=slerp(s).as_matrix();T[:,:3,3]=interpolate(position,s)
        return T
    alignment=RaDelftAlignment(ROOT/'services/datasets/radelft/calibration/Scene6/calibration.json',sorted((ROS/'rslidar_points').glob('*.npy')),ROS)
    lt=alignment.timestamps;ls=(lt-origin)/1e9;valid=(ls>=max(fs[0],ins[0]))&(ls<=min(fs[-1],ins[-1]))
    lidar_sampled=np.full((len(lt),4,4),np.nan);lidar_sampled[valid]=poses(ls[valid])
    pt=topics['gps_pos_type']['messages'];ptt=times(pt);labels=np.array([m['data'] for m in pt]);types=labels[np.clip(np.searchsorted(ptt,lt,side='right')-1,0,len(pt)-1)]
    review=(~valid)|(types!='RTK_INTEGER')
    position_cov=np.array([m['position_covariance'] for m in fix],dtype=float).reshape(-1,3,3)
    position_transport=np.array([basis@enu_basis(*x[:2]).T for x in llh])
    position_cov=position_transport@position_cov@position_transport.transpose(0,2,1)
    sampled_position_cov=np.array([[np.interp(ls,fs,position_cov[:,j,k]) for k in range(3)] for j in range(3)]).transpose(2,0,1)
    reported_att_cov=np.array([m['orientation_covariance'] for m in imu],dtype=float).reshape(-1,3,3)
    sampled_att_cov=np.full((len(lt),3,3),np.nan)
    sampled_att_cov[valid]=np.array([[np.interp(ls[valid],ins,reported_att_cov[:,j,k]) for k in range(3)] for j in range(3)]).transpose(2,0,1)
    np.savez_compressed(OUT/'T_enu_from_an_device_at_lidar.npz',timestamps_ns=lt,T_enu_from_an_device=lidar_sampled,valid=valid,review_required=review,position_type=types,
        datum_lat_lon_alt=ref,altitude_relative_m=np.interp(ls,fs,llh[:,2])-ref[2],position_covariance_enu_m2=sampled_position_cov,
        orientation_covariance_reported_rad2=sampled_att_cov,parent_frame=np.array('enu_at_first_gps_fix'),child_frame=np.array('an_device'),is_lidar_pose=np.array(False))
    with (OUT/'navigation_6dof_at_lidar.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['frame_index','timestamp_ns','valid','east_m','north_m','up_m','qx','qy','qz','qw','roll_deg','pitch_deg','yaw_deg','position_type','review_required'])
        for i,t in enumerate(lt):
            if valid[i]:
                T=lidar_sampled[i];r=Rotation.from_matrix(T[:3,:3]);values=[*T[:3,3],*r.as_quat(),*r.as_euler('xyz',degrees=True)]
            else:values=['']*10
            w.writerow([i,int(t),bool(valid[i]),*values,str(types[i]),bool(review[i])])
    with (OUT/'navigation_6dof_valid_only.tum').open('w') as f:
        f.write('# timestamp east north up qx qy qz qw; parent=enu_at_first_fix child=an_device; NOT LiDAR pose\n')
        for t,T in zip(lt[valid],lidar_sampled[valid]):
            values=[*T[:3,3],*Rotation.from_matrix(T[:3,:3]).as_quat()]
            f.write(f'{int(t)//10**9}.{int(t)%10**9:09d} '+' '.join(f'{v:.12f}' for v in values)+'\n')
    # A second 100Hz export preserves attitude sampling, without integrating noisy accelerations.
    covered=(ins>=fs[0])&(ins<=fs[-1]);nav=poses(ins[covered])
    np.savez_compressed(OUT/'navigation_6dof_imu_rate.npz',timestamps_ns=it[covered],T_enu_from_an_device=nav,datum_lat_lon_alt=ref)
    rpy=raw_rotation.as_euler('xyz',degrees=True);gyro=vectors(imu,'angular_velocity','xyz');acc=vectors(imu,'linear_acceleration','xyz')
    twist=np.array([[float(m['twist']['twist']['linear'][k]) for k in 'xyz'] for m in vel]);yaw_odom=np.unwrap(Rotation.from_quat(np.array([[float(m['pose']['pose']['orientation'][k]) for k in 'xyzw'] for m in odom])).as_euler('xyz')[:,2])
    # Quaternion derivatives are checked in body coordinates against the raw gyro.
    dq=(raw_rotation[:-1].inv()*raw_rotation[1:]).as_rotvec()/np.diff(ins)[:,None]
    gyro_error=np.linalg.norm(dq-(gyro[:-1]+gyro[1:])/2,axis=1)
    seconds=np.arange(max(fs[0],vs[0])+.5,min(fs[-1],vs[-1])-.5,.1)
    dh=(np.interp(seconds+.5,fs,llh[:,2])-np.interp(seconds-.5,fs,llh[:,2]))
    vz=np.interp(seconds,vs,twist[:,2])
    yaw=np.unwrap(raw_rotation.as_euler('xyz')[:,2]);grid_diff=np.rad2deg(np.arctan2(np.sin(np.interp(ins,os,yaw_odom)-yaw),np.cos(np.interp(ins,os,yaw_odom)-yaw)))
    convergence=np.rad2deg(np.arctan(np.tan(np.deg2rad(local_ll[:,1]-3))*np.sin(np.deg2rad(local_ll[:,0]))))
    gga=topics['gps_gga']['messages'];gga_samples=[m['data'].strip().split(',') for m in gga]
    # Fit full 6DoF hand-eye candidates against fresh deskewed pairs, with identical holdout split as the previous audit.
    pairs=load(ROOT/'reports/radelft_scene6_v4/odometry_audit/deskewed_icp_pairs.json');audit=load(ROOT/'reports/radelft_scene6_v4/odometry_audit/audit.json')
    train_ids=set(audit['fresh_deskewed_registration']['train_frames']);hold_ids=set(audit['fresh_deskewed_registration']['holdout_frames'])
    odom_origin=int(ot[0]);rows=[]
    for p in pairs:
        if p['i'] not in train_ids|hold_ids:continue
        s=np.array([p['t0_s'],p['t1_s']])+(odom_origin-origin)/1e9
        Ts=poses(s);A=np.linalg.inv(Ts[1])@Ts[0]
        rows.append(dict(i=p['i'],A=A,B=np.asarray(p['B'])))
    train=[r for r in rows if r['i'] in train_ids];hold=[r for r in rows if r['i'] in hold_ids]
    def residual(x,rows):
        R=Rotation.from_euler('xyz',x[:3],degrees=True).as_matrix();t=x[3:];errors=[]
        for row in rows:
            A,B=row['A'],row['B'];translation=A[:3,:3]@t+A[:3,3]-R@B[:3,3]-t
            angle=Rotation.from_matrix((A[:3,:3]@R).T@(R@B[:3,:3])).as_rotvec()
            errors.extend(translation);errors.extend(angle*5)
        return np.array(errors)
    fit=least_squares(lambda x:residual(x,train),[-9,3,-.8,.05,.08,0],bounds=([-30]*3+[-10]*3,[30]*3+[10]*3),loss='soft_l1',f_scale=.04,max_nfev=250,diff_step=1e-3)
    results={}
    for name,rows in [('train',train),('holdout',hold)]:
        e=residual(fit.x,rows).reshape(-1,6)
        results[name]=dict(pairs=len(rows),translation_3d_m=stats(np.linalg.norm(e[:,:3],axis=1)),translation_z_m=stats(abs(e[:,2])),rotation_deg=stats(np.linalg.norm(e[:,3:],axis=1)*180/np.pi/5))
    singular=np.linalg.svd(fit.jac,compute_uv=False)
    variance=float(np.sum(fit.fun**2)/max(1,len(fit.fun)-6));std=np.sqrt(np.diag(np.linalg.pinv(fit.jac.T@fit.jac))*variance)
    summary=dict(scope='Unflattened GNSS/IMU navigation-device pose candidate; NOT final LiDAR world poses or surveyed truth',
        frame_convention='T_enu_at_first_fix_from_an_device; metres, quaternion xyzw, right handed; GPS WGS84 ECEF to fixed local ENU; local-ENU attitude transported to same datum',
        datum=dict(latitude_deg=float(ref[0]),longitude_deg=float(ref[1]),reported_altitude_m=float(ref[2])),
        format={k:dict(msg_type=v['topic_info']['msg_type'],samples=len(v['messages']),first_example=v['messages'][len(v['messages'])//3]) for k,v in topics.items()},
        altitude_reported_m=stats(llh[:,2]),relative_altitude_change_m=float(np.ptp(llh[:,2])),fixed_enu_up_m=stats(position[:,2]),
        imu_roll_deg=stats(rpy[:,0]),imu_pitch_deg=stats(rpy[:,1]),imu_body_gyro_vs_quaternion_derivative_rad_s=stats(gyro_error),
        gps_vertical_velocity_m_s=stats(twist[:,2]),one_second_altitude_rate_vs_gps_vz_m_s=stats(abs(dh-vz)),
        odom_grid_yaw_minus_imu_enu_yaw_deg=stats(grid_diff),
        utm31_approximate_meridian_convergence_deg=stats(convergence),grid_yaw_difference_minus_approx_convergence_deg=stats(grid_diff-convergence),
        gga_field_uniques={key:sorted(set(m[index] for m in gga_samples if len(m)>index))[:30] for key,index in [('fix_quality',6),('satellites',7),('hdop',8),('geoid_separation',11)]},
        lidar_sampling=dict(frames=len(lt),valid_pose_frames=int(valid.sum()),invalid_frames=np.flatnonzero(~valid).tolist(),review_frames=int(review.sum())),
        diagnostic_hand_eye=dict(parameters_rpy_deg_tx_ty_tz_m=fit.x.tolist(),jacobian_singular_values=singular.tolist(),local_linear_parameter_std_deg_deg_deg_m_m_m=std.tolist(),
            fit_success=bool(fit.success),**results,deployed=False,
            caveat='Small/poorly excited rotations make translation weakly observable. Linear std excludes correlated navigation/ICP errors and is optimistic. No static transform or LiDAR world pose is certified from this fit.'),
        limitations=['GNSS fix and IMU may share a navigation solution; not statistically independent.',
            'ROS NavSatFix defines ellipsoid altitude, but dataset height datum is not independently verified; NMEA GGA is rounded and may be synthesized.',
            'Assumes published an_device GPS position and IMU orientation refer to the same body reference; antenna-to-IMU lever compensation is not documented.',
            'Initial 8 LiDAR frames have no IMU orientation coverage and are explicitly invalid, not filled with flat poses.',
            'GNSS downgrade intervals are retained with review flags, not treated as centimetre-accurate truth.',
            'The static LiDAR-to-an_device transform remains unvalidated; candidate poses are for an_device, not LiDAR.'],
        source_docs=['https://github.com/ros/common_msgs/blob/noetic-devel/sensor_msgs/msg/NavSatFix.msg','https://github.com/ros/common_msgs/blob/noetic-devel/sensor_msgs/msg/Imu.msg','https://github.com/ros/common_msgs/blob/noetic-devel/nav_msgs/msg/Odometry.msg'])
    save(OUT/'analysis.json',summary)
    fig,ax=plt.subplots(3,1,figsize=(14,10),layout='constrained')
    ax[0].plot(fs,llh[:,2]-ref[2],label='GPS reported altitude change');ax[0].plot(fs,position[:,2],label='Fixed local ENU up');ax[0].plot(os,np.zeros(len(os)),ls='--',label='Official flattened odom z');ax[0].set(ylabel='Height change [m]');ax[0].legend()
    ax[1].plot(ins,rpy[:,0],label='IMU roll');ax[1].plot(ins,rpy[:,1],label='IMU pitch');ax[1].set(ylabel='Angle [deg]');ax[1].legend()
    ax[2].plot(seconds,dh,label='1s altitude derivative');ax[2].plot(seconds,vz,label='GPS up velocity');ax[2].set(xlabel='Seconds from first GPS fix',ylabel='Vertical speed [m/s]');ax[2].legend()
    for a in ax:a.grid(alpha=.2)
    for period in audit['navigation_status']['position_type_intervals']:
        if period['label']!='RTK_INTEGER':
            for a in ax:a.axvspan((period['start_ns']-origin)/1e9,(period['end_ns']-origin)/1e9,color='orange',alpha=.12)
    fig.savefig(OUT/'height_attitude_validation.png',dpi=150);plt.close(fig)
    print(json.dumps({k:summary[k] for k in ['altitude_reported_m','relative_altitude_change_m','imu_roll_deg','imu_pitch_deg','one_second_altitude_rate_vs_gps_vz_m_s','odom_grid_yaw_minus_imu_enu_yaw_deg','lidar_sampling','diagnostic_hand_eye']},indent=2),flush=True)


if __name__=='__main__':main()
