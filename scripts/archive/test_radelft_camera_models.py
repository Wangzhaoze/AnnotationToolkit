"""Resumable real-image tests for YOLO detect/segment and SAM3 seven prompts."""
from pathlib import Path
import base64,io,json,sys,time,zlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from radelft_annotation_v2_raw import request,save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'services/workers/base'))
from yolo.mask_codec import decode_mask,SEMANTIC_CLASSES

def main():
    cfg=json.loads((ROOT/'configs/pipelines/radelft_scene6_hybrid_v3.json').read_text());data=Path(cfg['annotation_root']);run=data/'pipeline_runs'/cfg['scene']/cfg['run_id'];out=run/'camera_tests';out.mkdir(parents=True,exist_ok=True)
    timeline=json.loads((data/cfg['nuscenes_input_run']/'timeline.json').read_text())['frames'];coverage={};font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    for model in cfg['camera']['models']:
        rows=[]
        for frame in cfg['camera']['smoke_frames']:
            target=out/model/f'{frame:06d}.json'
            if target.exists():result=json.loads(target.read_text())
            else:
                payload=dict(model_id=model,score_threshold=.5 if model.startswith('sam3') else .25,text_prompts=cfg['camera']['sam3_prompts'] if model.startswith('sam3') else None,
                    items=[dict(frame_index=frame,image_path=timeline[frame]['camera']['rgb']['path'])])
                response=request('http://127.0.0.1:8010/infer/yolo',payload);result=response['results'][0];save(target,result)
            w,h=result['image_size'];annotations=result['annotations'];mask_count=0;pixels=0
            for a in annotations:
                assert np.isfinite([a['score'],*a['bbox_2d'].values()]).all()
                encoded=a.get('inference') or {}
                if encoded.get('segmentation'):
                    mask=decode_mask(encoded);assert mask.shape==(h,w);assert int(mask.sum())==encoded['mask_pixels'];mask_count+=1;pixels+=int(mask.sum())
            if model.endswith('segmentation') and annotations:assert mask_count==len(annotations)
            if model.startswith('sam3'):
                assert [r['prompt'] for r in result['prompts_completed']]==cfg['camera']['sam3_prompts']
                labels=np.array(Image.open(io.BytesIO(base64.b64decode(result['semantic_label_png_base64']))));assert labels.shape==(h,w) and set(np.unique(labels))<=set(range(8))
                path=out/model/f'{frame:06d}_labels.png';path.write_bytes(base64.b64decode(result['semantic_label_png_base64']))
            source=Path(timeline[frame]['camera']['rgb']['path'].replace('/workspace-data/radelft','D:/Datasets/RaDelft'));image=Image.open(source).convert('RGB');rgb=np.array(image).copy()
            colors={r['name']:r['color'] for r in SEMANTIC_CLASSES}
            for a in sorted(annotations,key=lambda a:a['score']):
                mask_record=a.get('inference') or {}
                if mask_record.get('segmentation'):
                    mask=decode_mask(mask_record);c=np.array(colors.get(a['class_name'],[210,210,210]));rgb[mask]=(rgb[mask]*.5+c*.5).astype(np.uint8)
            overlay=Image.fromarray(rgb);d=ImageDraw.Draw(overlay)
            for a in annotations:
                b=a['bbox_2d'];c=tuple(colors.get(a['class_name'],[210,210,210]));d.rectangle([b['x1'],b['y1'],b['x2'],b['y2']],outline=c,width=3)
                d.text((max(2,b['x1']),max(50,b['y1']-25)),f'{a["class_name"]} {a["score"]:.2f}',font=font,fill=c,stroke_width=1,stroke_fill='black')
            d.rectangle([0,0,w,45],fill='#07121f');d.text((12,10),f'{model} | frame {frame} | {mask_count} pixel masks',font=font,fill='white')
            overlay.save(out/model/f'{frame:06d}_overlay.jpg',quality=94)
            rows.append(dict(frame_index=frame,boxes=len(annotations),pixel_masks=mask_count,pixels=pixels,prompts=result.get('prompts_completed')))
            print(json.dumps(dict(model=model,**rows[-1])),flush=True)
        coverage[model]=rows
    save(out/'COMPLETE.json',dict(status='complete',models=coverage,prompts=cfg['camera']['sam3_prompts'],classes=SEMANTIC_CLASSES,
        tests='Real inference, finite boxes, true instance masks, exact mask roundtrip, original resolution, seven prompt coverage and indexed label values',
        applied_to_3d_tracking=False))

if __name__=='__main__':main()
