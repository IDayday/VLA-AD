"""Paired, same-camera inspection. Neither arm is written back to the training index."""
from pathlib import Path
import argparse
import subprocess
from PIL import Image, ImageDraw
from cohort import WORK, REC, TIMES, TASK, read, lines, digest, save
from retry import TRIAL, ROOT
from pixels import tile, GRAY
from focus import run


def check_camera(spec, row):
    sid=spec['sample_id']
    name=row['sample_id']
    original=Path(spec['before'])
    old=lines(original)[0]
    assert original.parent.name==sid and old['sample_id']==name
    orig_dir=original.parent.parent.parent/'rendered'
    revised_dir=TRIAL/'run/rendered'
    old_proof=read(orig_dir/(name+'.json'))
    proof=read(revised_dir/(name+'.json'))
    assert old_proof['manifest_sha256']==digest(original)
    assert all(old_proof[k]==proof[k] for k in ('seed','steps','sample_id','edited_frames'))
    for key in ('checkpoint','contract_sha256','architecture'):
        assert old_proof['load'][key]==proof['load'][key]
    assert old['source_frames_sha256']==row['source_frames_sha256']==digest(Path(row['source_frames']))
    assert digest(Path(row['objects'][0]['mask']['path']))==spec['mask_sha256']
    for ref in (row['objects'][0],old['objects'][0]):
        assert digest(Path(ref['reference_path']))==ref['reference_sha256']
    for folder,p in [(orig_dir,old_proof),(revised_dir,proof)]:
        assert digest(folder/(name+'.mp4'))==p['video_sha256']
    video=revised_dir/(name+'.mp4')
    frames=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=nb_read_frames','-of','csv=p=0',str(video)])
    assert int(frames.strip())==57
    meta=read(Path(row['source_frames']))
    paths=[orig_dir/name,revised_dir/name]
    panels=[Image.new('RGB',(896,704),GRAY) for _ in paths]
    for j,t in enumerate(TIMES):
        boxes=[a[t] for a in meta['projection_xyxy']]
        with Image.open(meta['files'][t]) as raw:
            src=raw.convert('RGB').resize((832,480),Image.Resampling.BICUBIC)
        for panel,folder in zip(panels,paths,strict=True):
            with Image.open(folder/f'{t:02d}.png') as im:
                dst=im.convert('RGB')
            panel.paste(tile(src,boxes,224,160),(j*224,0))
            panel.paste(tile(dst,boxes,224,160),(j*224,160))
            panel.paste(tile(dst,boxes,224,128,2.8),(j*224,576))
            if t==56:
                panel.paste(dst.resize((448,256)),(0,320))
                panel.paste(src.resize((448,256)),(448,320))
    return panels,dict(sample_id=sid,number=spec['number'],camera=spec['first_camera'],
            expected=spec['expected'],category=spec['category'],old_sha256=old_proof['video_sha256'],
            new_sha256=proof['video_sha256'],seconds=proof['seconds'])


def compile_pairs():
    report=read(REC/'condition-inputs.json')
    node=read(TRIAL/'run/complete.json')
    assert node['status']=='PASS' and node['cards']==node['completed']==16
    assert report['sha256']==node['manifest_sha256']==digest(TRIAL/'inputs.jsonl')
    items=lines(TRIAL/'inputs.jsonl')
    rows=[]
    records=[]
    for i,(spec,row) in enumerate(zip(report['samples'],items,strict=True)):
        rank=TRIAL/f'run/rank-{i:02}.jsonl'
        assert lines(rank)==[row]
        assert read(TRIAL/'run/rendered'/(row['sample_id']+'.json'))['manifest_sha256']==digest(rank)
        panels,evidence=check_camera(spec,row)
        summary=Image.new('RGB',(1168,280),'#102634')
        ImageDraw.Draw(summary).text((5,4),f"{spec['number']}   {spec['category']}   {spec['first_camera']}     prior / revised",fill='white')
        for j,(arm,panel) in enumerate(zip(('prior','revised'),panels,strict=True)):
            key=f"condition-pairs/{i:02}-{arm}"
            folder=WORK/'pixels'/key
            folder.mkdir(exist_ok=True,parents=True)
            panel.save(folder/'board.jpg',quality=94,subsampling=0)
            rows.append(dict(sample_id=key))
            summary.paste(panel.crop((0,160,896,320)).resize((728,130)),(0,20+j*130))
            summary.paste(panel.crop((0,320,448,576)).resize((225,130)),(729,20+j*130))
            summary.paste(panel.crop((672,576,896,704)).resize((213,130)),(955,20+j*130))
        summary.save(REC/f'paired/{i:02}.jpg',quality=94,subsampling=0)
        records.append(evidence)
    out=TRIAL/'reviews'
    run(rows,out,6)
    for i,record in enumerate(records):
        for arm in ('prior','revised'):
            record[arm]=read(out/f'condition-pairs/{i:02}-{arm}.json')['description']
    save(REC/'paired.json',records)


def verify_inputs():
    report=read(REC/'condition-inputs.json')
    assert report['sha256']==digest(TRIAL/'inputs.jsonl')
    for spec,r in zip(report['samples'],lines(TRIAL/'inputs.jsonl'),strict=True):
        path=Path(spec['before'])
        assert (path.parent.parent.parent/'rendered'/(r['sample_id']+'.json')).exists()
        old,=lines(path)
        assert old['sample_id']==r['sample_id']
        assert digest(Path(r['objects'][0]['mask']['path']))==spec['mask_sha256']
    print('verified',len(report['samples']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs-only',action='store_true')
    args=parser.parse_args()
    (REC/'paired').mkdir(exist_ok=True,parents=True)
    if args.inputs_only:
        verify_inputs()
    else:
        compile_pairs()
