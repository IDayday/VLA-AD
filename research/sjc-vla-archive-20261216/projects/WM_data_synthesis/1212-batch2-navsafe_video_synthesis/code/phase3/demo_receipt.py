"""Verify the isolated DSW render, six streams and nCoC backward pass."""
import argparse,subprocess
import numpy as np
from PIL import Image
from common import *
from camera import input_rgb

def probe(video):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=nb_read_frames,width,height,duration,r_frame_rate','-of','json',str(video)]))['streams'][0]
    if info['nb_read_frames']!='57' or info['r_frame_rate']!='8/1' or abs(float(info['duration'])-7.125)>1e-4:
        raise ValueError(str(video))
    return dict(info,sha256=digest(video))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trial',choices=['demo','workzone'],default='demo')
    a=parser.parse_args()
    p=ROOT/a.trial
    case,=read(p/'selected.json')
    key=case['sample_id']
    episode,=lines(p/'episodes.jsonl')
    if [item['sample_id'] for item in episode['cameras']]!=[key+'--CAM_F0']:raise ValueError('Unexpected physical cameras')
    if any(r['token']==case['token'] for r in lines(ROOT/'release/combined.jsonl')):
        raise ValueError('Smoke must remain held out')
    edge={};proof=None
    if read(p/'loader.json')['ids']!=[key] or read(p/'train/index/assembly.json')['accepted']!=1:
        raise ValueError('Decoder failure')
    if (p/'edge.json').exists():
        edge=read(p/'edge.json');proof,=edge['examples']
        if (edge['status']!='PASS' or proof['sample_id']!=key or edge['checkpoint']!=read(RANK)['checkpoint']
            or not np.isfinite(proof['loss']) or not all(np.isfinite(v) and v>0 for v in proof['gradient_norms'].values())):
            raise ValueError('Check training smoke')
    verdict=read(p/'visual.json')
    if digest(p/'review'/(key+'.jpg'))!=verdict['montage_sha256']:raise ValueError('Different contact sheet')
    videos={f.stem:probe(f) for f in sorted((p/'train/streams'/key).glob('*.mp4'))}
    if set(videos)!={'front_wide','front_tele','left_front','right_front','left_rear','right_rear'}:
        raise ValueError('Unexpected stream names')
    folder=p/'run/rendered'/(key+'--CAM_F0')
    files=read(TASK/'data/staged'/key/'CAM_F0.json')['files']
    if len(files)!=57:raise ValueError('Incomplete observations')
    dest=REC/('works-comparison.mp4' if a.trial=='demo' else 'works-retry.mp4')
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1664x480',
         '-r','8','-i','-','-an','-threads','2','-c:v','libx264','-pix_fmt','yuv420p','-crf','17',
         '-movflags','+faststart',str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
        for i,src in enumerate(files):
            with Image.open(folder/f'{i:02d}.png') as frame:
                pair=np.hstack((np.asarray(input_rgb(src)),np.asarray(frame.convert('RGB'))))
                if pair.shape!=(480,1664,3):raise ValueError(pair.shape)
                process.stdin.write(pair.tobytes())
        process.stdin.close()
        if process.wait():raise ValueError('Comparison encode')
    receipt=dict(status=verdict['status'],visual=verdict,training_update=False,in_formal_selection=False,
                 sample_id=key,edited=['CAM_F0'],streams=videos,comparison=probe(dest),expert=case['selected'],
                 steps=read(p/'plan.json')['steps'],feature='I-2 lateral avoidance and return',
                 original_margin_m=case['original_min_edit_gap_m'],technical='SIX_STREAMS_DECODER_PASS',
                 training=proof,checkpoint=edge.get('checkpoint'),
                 frozen_parameter_tensors=edge.get('frozen_parameter_tensors'),review=str(p/'review'/(key+'.jpg')))
    save_json(REC/('dsw.json' if a.trial=='demo' else 'dsw-retry.json'),receipt)
    print(verdict['status'],key,len(videos),receipt['comparison'])
if __name__=='__main__':main()
