"""Local SAM3 text-grounded instance + seven-class semantic segmentation.

One image encoding is shared across prompts. Masks are real model outputs,
preserved losslessly; polygons are only a lightweight display representation.
"""
from pathlib import Path
import os,sys,threading,time,gc
import numpy as np
from PIL import Image
from yolo.mask_codec import encode_mask,png_base64,polygons,SEMANTIC_CLASSES

class Sam3TextEngine:
    def __init__(self):self.lock=threading.Lock();self.model=None;self.processor=None;self.language={};self.processed=0

    def load(self,path):
        if self.model is not None:return
        import torch
        sys.path.insert(0,str(Path(os.getenv('WILDDET3D_SOURCE_ROOT',Path(__file__).resolve().parents[1]/'vendor/WildDet3D'))/'third_party/sam3'))
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        if not torch.cuda.is_available():raise RuntimeError('SAM3 segmentation needs the configured CUDA worker')
        self.model=build_sam3_image_model(checkpoint_path=str(path),load_from_HF=False,enable_segmentation=True)
        self.processor=Sam3Processor(self.model,resolution=1008,device='cuda',confidence_threshold=.5)
        # Fail if a checkpoint would silently leave any inference parameter random.
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        state=checkpoint.get('model',checkpoint);state={k.removeprefix('detector.'):v for k,v in state.items() if not k.startswith('tracker.')}
        missing=[name for name,_ in self.model.named_parameters() if name not in state]
        if missing:raise RuntimeError(f'SAM3 checkpoint lacks {len(missing)} model parameters: {missing[:8]}')
        del checkpoint,state;gc.collect();torch.cuda.empty_cache()

    def infer(self,request,profile):
        import torch
        prompts=request.text_prompts or [r['name'] for r in SEMANTIC_CLASSES]
        if len(set(prompts))!=len(prompts):raise ValueError('Text prompts must be unique')
        labels={r['name']:r for r in SEMANTIC_CLASSES}
        if not prompts or any(p not in labels for p in prompts):raise ValueError('Supported prompts: '+', '.join(labels))
        threshold=request.score_threshold if request.score_threshold is not None else .5
        results=[]
        with self.lock:
            self.load(profile['ckpt_path']);self.processor.set_confidence_threshold(threshold)
            for item in request.items:
                started=time.monotonic();image=Image.open(item.image_path).convert('RGB');w,h=image.size;annotations=[];completed=[]
                semantic=np.zeros((h,w),np.uint8);priority=np.zeros((h,w),np.float32)
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    state=self.processor.set_image(image)
                    for prompt in prompts:
                        self.processor.reset_all_prompts(state)
                        if prompt not in self.language:self.language[prompt]=self.model.backbone.forward_text([prompt],device='cuda')
                        state['backbone_out'].update(self.language[prompt]);state['geometric_prompt']=self.model._get_dummy_prompt()
                        state=self.processor._forward_grounding(state)
                        boxes=state['boxes'].float().cpu().numpy();scores=state['scores'].float().cpu().numpy();masks=state['masks'].squeeze(1).cpu().numpy()
                        for n,(bbox,score,mask) in enumerate(zip(boxes,scores,masks)):
                            mask=mask.astype(bool);encoded=encode_mask(mask);claim=mask&(float(score)>priority);semantic[claim]=labels[prompt]['id'];priority[claim]=score
                            annotations.append(dict(id=f'sam3-{item.frame_index}-{prompt}-{n}',class_name=prompt,score=float(score),bbox_2d=dict(zip(('x1','y1','x2','y2'),map(float,bbox))),
                                mask_polygons=polygons(mask),source_model=profile['name'],inference=dict(model_id=profile['id'],text_prompt=prompt,segmentation=True,
                                manual_prompt=False,checkpoint=Path(profile['ckpt_path']).name,**encoded)))
                        completed.append(dict(prompt=prompt,instances=len(scores),mask_pixels=int(np.sum(masks))))
                        del boxes,scores,masks
                    del state
                torch.cuda.synchronize();self.processed+=1
                if self.processed%16==0:torch.cuda.empty_cache()
                results.append(dict(frame_index=item.frame_index,annotations=annotations,image_size=[w,h],semantic_label_png_base64=png_base64(semantic),
                    semantic_classes=SEMANTIC_CLASSES,prompts_completed=completed,seconds=time.monotonic()-started,semantic_compositing='highest_instance_score',
                    model_id=profile['id']))
        return dict(provider='yolo',model_id=profile['id'],model_name=profile['name'],task=profile['task'],results=results)

engine=Sam3TextEngine()
