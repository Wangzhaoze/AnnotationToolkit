"""SAM3 full-image automatic van text grounding; no manual box prompt."""
import os,sys,time,json
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,'/workspace/services/workers/base/WildDet3D/third_party/sam3')
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.box_ops import box_cxcywh_to_xyxy
torch.set_num_threads(6)
t=time.monotonic();model=build_sam3_image_model(checkpoint_path='/workspace/services/workers/base/ckpts/yolo/sam3.pt',load_from_HF=False,enable_segmentation=False)
processor=Sam3Processor(model,resolution=JOB.get('resolution',1008),device='cuda')
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):language=model.backbone.forward_text(['van'],device='cuda')
print('SAM3_READY '+str(time.monotonic()-t),flush=True)
done=0
for item in JOB['items']:
    started=time.monotonic()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        state=processor.set_image(Image.open(item['image_path']).convert('RGB'))
        state['backbone_out'].update(language)
        out=model.forward_grounding(backbone_out=state['backbone_out'],find_input=processor.find_stage,geometric_prompt=model._get_dummy_prompt(),find_target=None)
        scores=(out['pred_logits'].sigmoid()*out['presence_logit_dec'].sigmoid().unsqueeze(1)).squeeze(-1)
        keep=scores>JOB.get('score_threshold',.35)
        boxes=box_cxcywh_to_xyxy(out['pred_boxes'][keep]);scores=scores[keep]
        boxes=boxes*torch.tensor([state['original_width'],state['original_height']]*2,device='cuda')
    torch.cuda.synchronize()
    record=dict(frame_index=item['frame_index'],prompt='van',resolution=JOB.get('resolution',1008),automatic_full_image=True,manual_prompt=False,
        boxes=boxes.float().cpu().tolist(),scores=scores.float().cpu().tolist(),seconds=time.monotonic()-started)
    print('VAN_JSON='+json.dumps(record,allow_nan=False),flush=True)
    del state,out,boxes,scores
    done+=1
    if done%32==0:torch.cuda.empty_cache()
