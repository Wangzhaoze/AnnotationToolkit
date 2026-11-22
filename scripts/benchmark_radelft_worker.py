"""Read-only OpenPCDet ablations. Sent into the existing GPU container by host."""
import copy,gc,json,logging,math,os,time,traceback
from pathlib import Path
import numpy as np
import torch
from pcdet.config import cfg as base_cfg,cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network,load_data_to_gpu
from pcdet.utils import common_utils
from app.main import _normalize_points


def emit(value):print('BENCHMARK_JSON='+json.dumps(value,allow_nan=False),flush=True)


def run(cfg_job):
    torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
    np.random.seed(663);torch.manual_seed(663)
    if cfg_job.get('register_voxelnext'):
        exec(cfg_job['register_voxelnext'],globals())
    cfg=copy.deepcopy(base_cfg)
    if cfg_job.get('yaml_text'):
        config_file=Path('/tmp/radelft_benchmark_'+cfg_job['model']+'.yaml');config_file.write_text(cfg_job['yaml_text'])
    else:config_file=Path(cfg_job['config_file'])
    cfg_from_yaml_file(str(config_file),cfg)
    if cfg.MODEL.NAME=='VoxelNeXt':
        from app.voxelnext_support import register_voxelnext
        register_voxelnext()
    cfg.MODEL.POST_PROCESSING.SCORE_THRESH=.01
    if 'POST_PROCESSING' in cfg.MODEL.get('DENSE_HEAD',{}):cfg.MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH=.01
    class FrameDataset(DatasetTemplate):
        def __len__(self):return 1
        def __getitem__(self,i):raise IndexError(i)
    logger=common_utils.create_logger();dataset=FrameDataset(dataset_cfg=cfg.DATA_CONFIG,class_names=cfg.CLASS_NAMES,training=False,root_path=None,logger=logger)
    model=build_network(model_cfg=cfg.MODEL,num_class=len(cfg.CLASS_NAMES),dataset=dataset)
    checkpoint=torch.load(cfg_job['checkpoint'],map_location='cpu',weights_only=False)
    state=checkpoint['model_state'];full,updated=model._load_state_dict(state,strict=False)
    missing_parameters=sorted(set(dict(model.named_parameters()))-set(updated))
    checkpoint_check=dict(model=cfg_job['model'],checkpoint=cfg_job['checkpoint'],total_state_keys=len(full),loaded_state_keys=len(updated),
        missing_parameters=missing_parameters,checkpoint_version=str(checkpoint.get('version')),config_file=str(config_file),class_names=list(cfg.CLASS_NAMES))
    emit(dict(event='checkpoint',**checkpoint_check))
    if missing_parameters:raise RuntimeError('Checkpoint/config mismatch: '+str(missing_parameters[:8]))
    del checkpoint,state,full,updated
    model.cuda().eval();gc.collect();torch.cuda.empty_cache()
    data_root=Path('/workspace-data/radelft/annotation_v1');cache=data_root/'cache/radelft/Scene6/points'
    pose=np.load(data_root/'odometry/Scene6/lidar_tracking_v1/poses.npz');poses=pose['T_map_from_lidar'];times=pose['timestamps_ns']
    raw_files=sorted(Path('/workspace-data/radelft/Scene6/rosDS/rslidar_points').glob('*.npy'))
    points_cache={}
    raw0=np.load(raw_files[0]);xyz0=np.column_stack([raw0[k] for k in ('x','y','z')]);valid0=np.isfinite(xyz0).all(1)
    ids0=np.flatnonzero(valid0)%128;angles=np.arctan2(xyz0[valid0,2],np.linalg.norm(xyz0[valid0,:2],axis=1))
    beam_order=np.argsort([np.median(angles[ids0==i]) if np.any(ids0==i) else float('inf') for i in range(128)])
    ring_cache={}
    def points(i):
        if i not in points_cache:
            paths=list(cache.glob('*/'+raw_files[i].name));assert len(paths)==1
            points_cache[i]=np.load(paths[0]).astype(np.float32,copy=False)
        return points_cache[i]
    feature_count=len(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.src_feature_list)
    for variant in cfg_job['variants']:
      for frame in cfg_job['frames']:
        t=time.monotonic();np.random.seed(663);torch.manual_seed(663)
        try:
            settings=cfg_job['settings'][variant];count=settings.get('sweeps',1);per_sweep=settings.get('sample_points')
            theta=math.radians(settings.get('yaw_degrees',0));R=np.array([[math.cos(theta),-math.sin(theta),0],[math.sin(theta),math.cos(theta),0],[0,0,1]],dtype=np.float32)
            offset=np.array([settings.get('tile_x',0),0,settings.get('z_shift',0)],dtype=np.float32)
            chunks=[]
            for j in range(count):
                index=frame-j;x=points(index).copy()
                if settings.get('beams'):
                    if index not in ring_cache:
                        organized=np.load(raw_files[index]);v=np.isfinite(np.column_stack([organized[k] for k in ('x','y','z')])).all(1)
                        ring_cache[index]=np.flatnonzero(v)%128
                        assert len(ring_cache[index])==len(x)
                    stride=128//settings['beams'];selected=beam_order[settings.get('beam_phase',0)::stride]
                    x=x[np.isin(ring_cache[index],selected)]
                if j:
                    T=np.linalg.inv(poses[frame])@poses[index];x[:,:3]=x[:,:3]@T[:3,:3].T+T[:3,3]
                x[:,:3]=(x[:,:3]-offset)@R.T
                lo=np.array(cfg.DATA_CONFIG.POINT_CLOUD_RANGE[:3]);hi=np.array(cfg.DATA_CONFIG.POINT_CLOUD_RANGE[3:])
                valid=np.isfinite(x).all(1)&np.all((x[:,:3]>=lo)&(x[:,:3]<hi),axis=1)&~((abs(x[:,0])<1)&(abs(x[:,1])<1))
                x=x[valid]
                if settings.get('intensity')=='unit':x[:,3]/=255.
                if settings.get('intensity')=='zero':x[:,3]=0
                x[:,3]*=settings.get('intensity_scale',1.)
                if per_sweep and len(x)>per_sweep:
                    rng=np.random.default_rng(663+j);x=x[rng.choice(len(x),per_sweep,replace=False)]
                if feature_count>4:x=np.c_[x,np.full((len(x),1),(int(times[frame])-int(times[index]))/1e9,dtype=np.float32)]
                chunks.append(x[:,:feature_count])
            x=np.concatenate(chunks,axis=0)
            if variant=='legacy':x=_normalize_points(points(frame),model_point_cloud_range=cfg.DATA_CONFIG.POINT_CLOUD_RANGE,target_num_point_features=feature_count)
            for processor in cfg.DATA_CONFIG.DATA_PROCESSOR:
                if processor.NAME=='shuffle_points':processor.SHUFFLE_ENABLED.test=settings.get('shuffle',True)
            input_points=len(x);item=dataset.prepare_data(dict(points=x,frame_id=frame));voxel_count=len(item.get('voxel_coords',[]))
            batch=dataset.collate_batch([item]);load_data_to_gpu(batch)
            with torch.inference_mode():pred,_=model(batch)
            torch.cuda.synchronize();p=pred[0];b=p['pred_boxes'].detach().cpu().numpy();s=p['pred_scores'].detach().cpu().numpy();lab=p['pred_labels'].detach().cpu().numpy()
            b[:,:3]=b[:,:3]@R+offset;b[:,6]-=theta
            if b.shape[1]>=9:b[:,7:9]=b[:,7:9]@R[:2,:2]
            annotations=[]
            for k in range(len(b)):
                row=dict(id=f'{frame}-{k}',class_name=cfg.CLASS_NAMES[int(lab[k])-1],score=float(s[k]),center=dict(zip('xyz',map(float,b[k,:3]))),
                    size=dict(zip('xyz',map(float,b[k,3:6]))),yaw=float(b[k,6]),roll=0.,pitch=0.,source_model=cfg_job['model'],source_stage='detected',coord_frame='lidar')
                if b.shape[1]>=9:row['model_velocity_xy']=b[k,7:9].tolist()
                annotations.append(row)
            emit(dict(event='prediction',model=cfg_job['model'],variant=variant,frame_index=frame,settings=settings,input_points=input_points,
                voxel_count=voxel_count,seconds=time.monotonic()-t,annotations=annotations,checkpoint_check=checkpoint_check))
            del batch,item,pred,p,b,x;torch.cuda.empty_cache()
        except Exception as error:
            emit(dict(event='error',model=cfg_job['model'],variant=variant,frame_index=frame,error=str(error),traceback=traceback.format_exc()))
            torch.cuda.empty_cache()


if __name__=='__main__':
    try:run(JOB)
    except Exception as e:
        emit(dict(event='model_error',model=JOB['model'],error=str(e),traceback=traceback.format_exc()));raise
