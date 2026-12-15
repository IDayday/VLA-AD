"""Check the designated smoke run and pair its source frames with the generated frames."""
from pathlib import Path
import json,subprocess
import numpy as np
from PIL import Image
from camera import input_rgb,sha
from extension_windows import ROOT,TASK
from geometry import save_json


def read(path):return json.loads(path.read_text())


def main():
    p=ROOT/'pilot'
    case,=read(p/'stage/combined/scenes-for-training.json')
    key=case['sample_id']
    checkpoint=read(TASK/'inputs/navsafe-ranking-7000.json')['checkpoint']
    edge=read(p/'edge.json')
    proof,=edge['examples']
    job=read(p/'plan.json')
    streams=read(p/'streams.json')
    index,=read(p/'train/index/manifest.json')
    full=read(ROOT/'qualified-7000/selected.json')
    if (edge['status']!='PASS' or edge['checkpoint']!=checkpoint or proof['sample_id']!=key or
        read(p/'loader.json')['ids']!=[key] or read(p/'train/index/assembly.json')['accepted']!=1 or
        len(streams['streams'])!=6 or any(r['token']==case['token'] for r in full) or
        index['actor_references']!=['commons_19'] or not np.isfinite(proof['loss'])):
        raise ValueError('Unexpected pilot results')
    file=TASK/'records/extension-v6-comparison.mp4'
    folder=p/'run/rendered'/(key+'--CAM_F0')
    files=read(TASK/'data/staged'/key/'CAM_F0.json')['files']
    if len(files)!=57:raise ValueError('Incomplete inputs')
    raw=[]
    for i,name in enumerate(files):
        with Image.open(folder/f'{i:02d}.png') as generated:
            raw.append(np.hstack((np.asarray(input_rgb(name)),np.asarray(generated.convert('RGB')))).tobytes())
    subprocess.run(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1664x480',
                    '-r','8','-i','-','-an','-threads','2','-c:v','libx264','-pix_fmt','yuv420p','-crf','17',
                    '-movflags','+faststart',str(file)],input=b''.join(raw),check=True)
    video=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=nb_read_frames,width,height,duration,r_frame_rate','-of','json',str(file)]))['streams'][0]
    if video['nb_read_frames']!='57' or video['r_frame_rate']!='8/1':raise ValueError('Comparison failure')
    result=dict(status='TECHNICAL_PASS',scope='DSW smoke only, independent of the 7000 selected decisions',
            sample_id=key,model=checkpoint,physical_edits=['CAM_F0'],slots=6,steps=job['steps'],seed=job['seed'],
            vehicle='commons_19',ego_mps=case['speed'],lead_mps=case['event']['lead_mps'],
            headway_s=case['event']['headway_s'],original_min_edit_gap_m=case['original_min_edit_gap_m'],
            original_forward_m=case['original_poses_local'][-1][0],expert_forward_m=case['poses_local'][-1][0],
            loss=proof['loss'],frozen_parameter_tensors=edge['frozen_parameter_tensors'],
            comparison=str(file),comparison_sha256=sha(file),video=video,
            source_audit=str(p/'review/manifest.json'),train_receipt=str(p/'edge.json'))
    save_json(TASK/'records/extension-dsw-smoke.json',result)
    print('TECHNICAL_PASS',video)


if __name__=='__main__':main()
