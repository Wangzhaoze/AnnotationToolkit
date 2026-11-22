"""Verify frame completeness and decode both delivered videos end to end."""
from pathlib import Path
import hashlib
import json
import subprocess

import imageio_ffmpeg
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/radelft_scene6_v4/continuous_0580_0679'


def main():
    result=json.loads((OUT/'sequence_predictions.json').read_text())
    indices=[r['frame_index'] for r in result['frames']]
    assert indices==list(range(result['start_frame'],result['end_frame']+1))
    for i in indices:
        with Image.open(OUT/'frames'/f'{i:06d}.jpg') as image:
            assert image.size==(1936,1216);image.verify()
    videos=[]
    for spec in (result['full_video'],result['slow_comparison']):
        path=OUT/spec['file'];frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(path))
        assert frames==len(indices) and abs(seconds-spec['duration_s'])<.05
        decoded=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-v','error','-progress','pipe:1',
            '-i',str(path),'-f','null','-'],capture_output=True,text=True,check=True)
        assert not decoded.stderr.strip(),decoded.stderr
        last_frames=[int(line.split('=')[1]) for line in decoded.stdout.splitlines() if line.startswith('frame=')]
        assert last_frames[-1]==len(indices)
        videos.append(dict(file=spec['file'],frames=frames,duration_s=seconds,decoded_without_errors=True,bytes=path.stat().st_size))
    verification=dict(status='passed',frames_contiguous=True,overlays_verified=len(indices),videos=videos)
    (OUT/'video_validation.json').write_text(json.dumps(verification,indent=2))
    files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json']
    manifest=dict(calibration_id=result['calibration_id'],frame_range=[result['start_frame'],result['end_frame']],
        files={str(p.relative_to(ROOT)).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files})
    (OUT/'delivery_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(verification,indent=2),flush=True)


if __name__=='__main__':main()
