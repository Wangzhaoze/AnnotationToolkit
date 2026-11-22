"""CPU worker API for CamLabel3D-derived LiDAR-only offline annotation tracks."""
from __future__ import annotations
import threading
from dataclasses import dataclass,field
from typing import Literal,Callable,Any
from uuid import uuid4
from pydantic import BaseModel,Field,model_validator
from tracking.offline import OfflineLidarTracker

TrackingMethod=Literal['lidar_only']
TrackingProgressCallback=Callable[[int,int,int],None]


class TrackingCancelled(RuntimeError):pass


class Vector3(BaseModel):
    x:float
    y:float
    z:float


class TrackingBox3D(BaseModel):
    id:str
    class_name:str
    score:float=0
    center:Vector3
    size:Vector3
    yaw:float=0
    roll:float=0
    pitch:float=0
    source_model:str='manual'
    coord_frame:Literal['lidar']='lidar'
    track_id:str|None=None
    track_locked:bool=False
    source_stage:Literal['manual','detected','interpolated','predicted']|None=None
    motion_state:Literal['static','dynamic','uncertain']|None=None
    world_frame:str|None=None
    world_center:Vector3|None=None
    world_velocity:Vector3|None=None
    world_rotation_xyzw:list[float]|None=None
    tracking:dict[str,Any]|None=None
    detection:dict[str,Any]|None=None


class TrackingConfig(BaseModel):
    method:TrackingMethod='lidar_only'
    input_score_threshold:float=Field(default=.5,ge=0,le=1)
    max_missed_frames:int=Field(default=10,ge=0)
    association_distance_m:float=Field(default=3.,gt=0)
    min_hits:int=Field(default=3,ge=2)
    max_fill_gap_frames:int=Field(default=30,ge=0)
    backfill_frames:int=Field(default=50,ge=0)
    forward_frames:int=Field(default=20,ge=0)
    max_range_m:float=Field(default=60,gt=0)
    require_point_support:bool=True
    track_id_prefix:str=''
    trajectory_yaw_smoothing:bool=False
    yaw_window_seconds:float=Field(default=.5,gt=0,le=2)
    yaw_trajectory_weight:float=Field(default=.35,ge=0,le=1)

    @model_validator(mode='before')
    @classmethod
    def migrate(cls,value):
        value=dict(value)
        if value.get('method') in {'kalman_filter','greedy_cv'}:value['method']='lidar_only'
        if value.get('input_score_threshold') is None:value['input_score_threshold']=.5
        return value


class TrackingFrameInput(BaseModel):
    frame_index:int
    timestamp:float
    annotations:list[TrackingBox3D]
    ego_pose:list[list[float]]|None=None
    point_cloud_path:str|None=None
    world_frame:str='lidar_scene_map'
    pose_review_required:bool=False


class TrackingJobCreateRequest(BaseModel):
    config:TrackingConfig=Field(default_factory=TrackingConfig)
    frames:list[TrackingFrameInput]


class TrackingFrameResult(BaseModel):
    frame_index:int
    annotations:list[TrackingBox3D]


class TrackingJobStatusResponse(BaseModel):
    job_id:str
    status:Literal['queued','running','completed','failed','cancelled']
    total_frames:int
    completed_frames:int=0
    current_frame:int|None=None
    error:str|None=None


class TrackingJobResultResponse(BaseModel):
    job_id:str
    method:TrackingMethod
    results:list[TrackingFrameResult]
    report:dict[str,Any]=Field(default_factory=dict)


class TrackingService:
    def track(self,frames,config,progress_callback=None,cancel_event=None):
        if cancel_event and cancel_event.is_set():raise TrackingCancelled()
        tracker=OfflineLidarTracker()
        try:
            results,self.report=tracker.run([f.model_dump(mode='json') for f in frames],config.model_dump(),progress_callback,
                                           cancelled=cancel_event.is_set if cancel_event else None)
        except RuntimeError:
            if cancel_event and cancel_event.is_set():raise TrackingCancelled()
            raise
        return {row['frame_index']:[TrackingBox3D.model_validate(a) for a in row['annotations']] for row in results}


@dataclass
class WorkerTrackingJob:
    job_id:str
    request:TrackingJobCreateRequest
    status:str='queued'
    completed_frames:int=0
    current_frame:int|None=None
    error:str|None=None
    result:TrackingJobResultResponse|None=None
    cancel_event:threading.Event=field(default_factory=threading.Event)
    lock:threading.Lock=field(default_factory=threading.Lock)

    def snapshot(self):
        with self.lock:
            return TrackingJobStatusResponse(job_id=self.job_id,status=self.status,total_frames=len(self.request.frames),
                completed_frames=self.completed_frames,current_frame=self.current_frame,error=self.error)

    def update_progress(self,completed,total,current):
        with self.lock:self.completed_frames=completed;self.current_frame=current


class TrackingEngine:
    def __init__(self):self._jobs={};self._lock=threading.Lock()
    def create_job(self,request):
        job=WorkerTrackingJob(str(uuid4()),request)
        with self._lock:self._jobs[job.job_id]=job
        threading.Thread(target=self._run_job,args=(job,),name='lidar-offline-'+job.job_id,daemon=True).start()
        return job.snapshot()
    def get_status(self,job_id):return self._jobs[job_id].snapshot()
    def cancel(self,job_id):self._jobs[job_id].cancel_event.set();return self.get_status(job_id)
    def get_result(self,job_id):
        job=self._jobs[job_id]
        if job.status!='completed' or job.result is None:raise RuntimeError('Tracking result is not complete')
        return job.result
    def _run_job(self,job):
        try:
            with job.lock:job.status='running'
            service=TrackingService();tracked=service.track(job.request.frames,job.request.config,job.update_progress,job.cancel_event)
            if job.cancel_event.is_set():raise TrackingCancelled()
            result=TrackingJobResultResponse(job_id=job.job_id,method='lidar_only',
                results=[TrackingFrameResult(frame_index=f.frame_index,annotations=tracked.get(f.frame_index,[])) for f in job.request.frames],report=service.report)
            with job.lock:job.result=result;job.status='completed';job.completed_frames=len(job.request.frames);job.current_frame=None
        except TrackingCancelled:
            with job.lock:job.status='cancelled';job.current_frame=None
        except Exception as exc:
            with job.lock:job.status='failed';job.error=str(exc);job.current_frame=None


engine=TrackingEngine()
