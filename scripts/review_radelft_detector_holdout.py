"""Render all held-out time samples with the fixed proposal policy."""
from pathlib import Path
import io,json
import numpy as np
from PIL import Image,ImageDraw
from propose_radelft_vehicles import OUT,DATA,SID,fetch,propose
from review_radelft_detector_benchmark import overlay,FONT


def main():
    by={}
    for model in ['centerpoint','voxelnext']:
        p=OUT/f'holdout_{model}_nuscenes.jsonl'
        for line in p.read_text().splitlines():
            row=json.loads(line)
            if row.get('event')=='prediction' and row['variant']=='beam32_deterministic':by.setdefault(row['frame_index'],{})[model]=row['annotations']
    files=sorted(Path('D:/Datasets/RaDelft/Scene6/rosDS/rslidar_points').glob('*.npy'));rows=[];thumbs=[]
    gallery=OUT/'holdout_review';gallery.mkdir(exist_ok=True)
    for frame,raw in sorted(by.items()):
        detail=fetch(f'/sequences/{SID}/frames/{frame}');cache=next((DATA/'cache/radelft/Scene6/points').glob('*/'+files[frame].name))
        boxes,meta=propose(raw,np.load(cache),.5)
        with __import__('urllib.request',fromlist=['urlopen']).urlopen('http://127.0.0.1:8000'+detail['asset_urls']['camera']['rgb'],timeout=30) as response:
            image=Image.open(io.BytesIO(response.read())).convert('RGB')
        image=overlay(image,boxes,detail['calibration'],f'Fixed 32-channel ensemble | index {frame} / UI {frame+1} | no per-frame tuning')
        image.save(gallery/f'{frame:06d}.jpg',quality=93);thumbs.append(image.resize((726,456)))
        record=dict(frame_index=frame,annotations=boxes,proposal_metadata=meta,review_status='automatic_unreviewed')
        (gallery/f'{frame:06d}.json').write_text(json.dumps(record,indent=2),encoding='utf-8');rows.append(record)
    sheet=Image.new('RGB',(1452,456*4),'#09131f')
    for i,tile in enumerate(thumbs):sheet.paste(tile,((i%2)*726,(i//2)*456))
    sheet.save(OUT/'holdout_contact_sheet.jpg',quality=94)
    (OUT/'holdout_proposals.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    entry=OUT/'index.html';text=entry.read_text(encoding='utf-8')
    if 'id="holdout-gallery"' not in text:
        links=' · '.join(f'<a href="holdout_review/{i:06d}.jpg">{i}</a>' for i in sorted(by))
        text=text.replace('<h2>实测对照表',f'<section id="holdout-gallery"><h2>固定方案的8个时间样本</h2><p>含6个未用于挑选初始配置的邻近帧。全部样本均保留，未筛选表现；可见遗漏、类别变化和框形状变化，不能把本次双目标成功当成全场景已解决。</p><img src="holdout_contact_sheet.jpg"><p>{links}</p><p><a href="holdout_proposals.jsonl">全部时间样本候选和冲突</a></p></section><h2>实测对照表',1)
        entry.write_text(text,encoding='utf-8')
    print(json.dumps(dict(frames=sorted(by),proposals=[len(r['annotations']) for r in rows])),flush=True)


if __name__=='__main__':main()
