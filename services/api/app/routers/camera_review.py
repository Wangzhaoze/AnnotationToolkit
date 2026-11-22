"""Human review endpoints; all label-changing actions require explicit confirmation."""
from fastapi import APIRouter,HTTPException,Response
from pydantic import BaseModel,Field
from typing import Any
from app.dependencies import annotation_store,dataset_registry
from app.services.camera_review import CameraReviewService,ReviewConflict

router=APIRouter(tags=['camera-review']);service=CameraReviewService(annotation_store)

class Decision(BaseModel):
    action:str
    scope:str='box'
    confirmed:bool=False
    note:str=''
    box:dict[str,Any]|None=None
    track_id:str|None=None
    propagate_size:bool=False

class Undo(BaseModel):confirmed:bool=False

def call(sid,fn,*args,**kwargs):
    try:
        dataset_registry.get(sid);return fn(sid,*args,**kwargs)
    except ReviewConflict as exc:raise HTTPException(409,str(exc)) from exc
    except (KeyError,FileNotFoundError) as exc:raise HTTPException(404,str(exc)) from exc
    except ValueError as exc:raise HTTPException(400,str(exc)) from exc

@router.get('/sequences/{sid}/camera-review/status')
def status(sid:str):return call(sid,service.status)

@router.get('/sequences/{sid}/camera-review/issues')
def issues(sid:str,category:str='problem',status:str='pending',track_id:str|None=None,frame:int|None=None,issue_type:str|None=None,offset:int=0,limit:int=30):
    return call(sid,service.issues,category,status,track_id,frame,issue_type,offset,limit)

@router.get('/sequences/{sid}/camera-review/tracks')
def tracks(sid:str,category:str='all',search:str='',limit:int=80):return call(sid,service.tracks,category,search,limit)

@router.get('/sequences/{sid}/camera-review/issues/{issue_id}')
def issue(sid:str,issue_id:str):return call(sid,service.issue,issue_id)[0]

@router.get('/sequences/{sid}/camera-review/issues/{issue_id}/evidence')
def evidence(sid:str,issue_id:str,crop:bool=False,overlay:bool=True):return Response(call(sid,service.evidence,issue_id,crop,overlay),media_type='image/jpeg',headers={'Cache-Control':'no-store'})

@router.get('/sequences/{sid}/camera-review/frames/{index}/segmentation')
def segmentation(sid:str,index:int):return Response(call(sid,service.segmentation_evidence,index),media_type='image/jpeg',headers={'Cache-Control':'no-store'})

@router.post('/sequences/{sid}/camera-review/issues/{issue_id}/decision')
def decide(sid:str,issue_id:str,payload:Decision):return call(sid,service.action,issue_id,payload.model_dump())

@router.post('/sequences/{sid}/camera-review/issues/{issue_id}/recheck')
def recheck(sid:str,issue_id:str):return call(sid,service.recheck,issue_id)

@router.get('/sequences/{sid}/camera-review/history')
def history(sid:str):return call(sid,service.history)

@router.post('/sequences/{sid}/camera-review/prepare-edit')
def prepare_edit(sid:str):return call(sid,service.prepare_manual_edit)

@router.post('/sequences/{sid}/camera-review/actions/{action_id}/undo')
def undo(sid:str,action_id:str,payload:Undo):return call(sid,service.undo,action_id,payload.confirmed)
