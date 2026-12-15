"""Verify alternative supervision on earlier edited pixels without launching another GPU."""
from common import *
from camera import sha
from prepare_inputs import render_identity
from inventory import stats
import subprocess
def main():
    p=ROOT/'existing-smoke'
    p.mkdir(exist_ok=True)
    history=read(TASK/'data/dsw-reviewed-samples/index/manifest.json')
    published={r['sample_id']:r for r in history}
    old={r['sample_id']:r for r in read(SOURCE) if r['sample_id'] in published}
    picked=[];review=[]
    for r in lines(ROOT/'experts/accepted.jsonl'):
        key=r['sample_id']
        if key not in old or r['selected']['family']=='earlier':continue
        if render_identity(r)!=render_identity(old[key]):raise ValueError(key)
        src=published[key]
        if src['scene_token']!=r['token']:raise ValueError('Token mismatch')
        for view in src['views'].values():
            if not view.get('audit'):continue
            receipt=Path(view['audit']['receipt'])
            if sha(receipt.with_suffix('.mp4'))!=read(receipt)['video_sha256']:raise ValueError('Changed renders')
            for file in (receipt,receipt.with_suffix(''),receipt.with_suffix('.mp4')):
                target=p/'rendered'/file.name
                target.parent.mkdir(exist_ok=True)
                if not target.is_symlink():target.symlink_to(file.resolve())
                if not target.samefile(file):raise ValueError(target)
        picked.append(r)
        review.append(dict(id=key,previous=stats(old[key]['poses_local']),now=stats(r['poses_local']),
            native=r['selected']['native_metrics'],published_clip=src['video_dir']))
    if not picked:raise ValueError('No paired render')
    save_json(p/'labels.json',picked)
    save_json(p/'paired.json',review)
    subprocess.run(['bash','code/run.sh','build_training',str(p/'labels.json'),str(p/'rendered'),str(p/'train'),'--workers','1'],check=True)
    if read(p/'train/index/assembly.json')['accepted']!=len(picked):raise ValueError('Rejected smoke case')
    subprocess.run(['bash','code/run.sh','verify_index',str(p/'train/index'),str(p/'loader.json'),'--workers','1'],check=True)
    print('VERIFIED_PRIOR_EDITS',len(picked),flush=True)
if __name__=='__main__':main()
