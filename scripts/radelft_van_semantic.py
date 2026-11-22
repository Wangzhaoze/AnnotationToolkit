"""Run resumable SAM3 van subtype evidence in the existing GPU container."""
from pathlib import Path
import argparse,json,subprocess,gzip,os
from radelft_annotation_v2_raw import RUN,ROOT,request,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--frames',nargs='+',type=int);p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=2792);p.add_argument('--resolution',type=int,default=1008);p.add_argument('--skip-impossible-geometry',action='store_true');args=p.parse_args()
    output=RUN/('van_2d' if args.resolution==1008 else f'van_2d_{args.resolution}')
    if not (RUN/'timeline.json').is_file():save(RUN/'timeline.json',request('http://127.0.0.1:8000/sequences/74a46371-f4dd-53d5-b3dd-ab8f6949477a/timeline'))
    frames=json.loads((RUN/'timeline.json').read_text())['frames'];items=[]
    for i in args.frames if args.frames else range(args.start,args.end+1):
        if (output/f'{i:06d}.json').is_file():continue
        if args.skip_impossible_geometry:
            from radelft_annotation_v2_fuse import RULE
            paths=[RUN/'raw'/m/f'{i:06d}.json.gz' for m in ('centerpoint','voxelnext')]
            if all(path.is_file() for path in paths):
                rows=[b for path in paths for b in json.loads(gzip.decompress(path.read_bytes()))['annotations']]
                possible=any(b['class_name'] in ('car','truck','bus') and b['score']>RULE['score_strictly_above'] and
                    all(lo<=b['size'][axis]<=hi for axis,lo,hi in zip('xyz',RULE['van_dimensions_min'],RULE['van_dimensions_max'])) for b in rows)
                if not possible:
                    save(output/f'{i:06d}.json',dict(frame_index=i,boxes=[],scores=[],prompt='van',resolution=args.resolution,
                        skipped_no_eligible_lidar_van_geometry=True,automatic_full_image=False,manual_prompt=False));continue
        camera=frames[i]['camera'].get('rgb')
        if camera and camera.get('available'):items.append(dict(frame_index=i,image_path=camera['path']))
        else:save(output/f'{i:06d}.json',dict(frame_index=i,boxes=[],scores=[],unavailable=True))
    if not items:print('Van evidence already complete');return
    source='JOB='+repr(dict(items=items,score_threshold=.35,resolution=args.resolution))+'\n'+(ROOT/'scripts/radelft_van_semantic_worker.py').read_text()
    child=subprocess.Popen(['docker','compose','exec','-T','worker-base','python','-u','-'],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    child.stdin.write(source);child.stdin.close();done=0
    with (ROOT/'reports/radelft_scene6_v4/van_semantics_v2.log').open('a',encoding='utf-8') as log:
        for line in child.stdout:
            log.write(line);log.flush()
            if line.startswith('VAN_JSON='):
                row=json.loads(line.split('=',1)[1]);save(output/f'{row["frame_index"]:06d}.json',row);done+=1
                if done%32==0 or args.frames:print(json.dumps(dict(done=done,total=len(items),frame=row['frame_index'],boxes=len(row['boxes']),seconds=row['seconds'])),flush=True)
            elif 'missing' in line.lower() or 'SAM3_READY' in line or 'Error' in line or 'Traceback' in line:print(line.rstrip(),flush=True)
    if child.wait()!=0:raise RuntimeError('SAM3 semantic process failed; completed frames remain available for resume')


if __name__=='__main__':main()
