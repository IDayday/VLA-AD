"""Reuse the corrected front render and test its second view before the bulk sign cohort."""
import json,hashlib
from common import *
from batch_edits import freeze
from budget import register
def main():
    source=ROOT/'sign-trial'
    case,=read(source/'selected.json')
    key=case['sample_id']
    dest=ROOT/'sign-pair';dest.mkdir(exist_ok=True)
    prototype=next(r for r in lines(ROOT/'dlc-run/smoke/node-000.jsonl') if r['sample_id']==key)
    cameras=[r for r in lines(ROOT/'dlc-run/revised-inputs/camera-edits.jsonl') if r['sample_id'].split('--')[0]==key]
    episode=dict(prototype,cameras=cameras)
    front=[r for r in cameras if r['sample_id'].endswith('--CAM_F0')]
    if len(front)!=1 or len(cameras)!=2:raise ValueError('Expected the existing front and one sibling')
    prior=source/'run/rendered'/(key+'--CAM_F0')
    proof=read(prior.with_suffix('.json'))
    encoded=''.join(json.dumps(r,sort_keys=True)+'\n' for r in front)
    if hashlib.sha256(encoded.encode()).hexdigest()!=proof['manifest_sha256']:
        raise ValueError('The exact corrected front conditions must match before reuse')
    rendered=dest/'run/rendered';rendered.mkdir(exist_ok=True,parents=True)
    for suffix in ['', '.json','.mp4']:
        src=prior.with_name(prior.name+suffix)
        target=rendered/src.name
        if not target.is_symlink():target.symlink_to(src.resolve(strict=True))
        if not target.samefile(src):raise ValueError('Different front clip')
    manifest=dest/'episodes.jsonl';freeze(manifest,[episode])
    save_json(dest/'selected.json',[case])
    save_json(dest/'scenes-for-training.json',[case])
    save_json(dest/'plan.json',dict(status='DSW_PAIR_CORRECTIVE',submitted=False,steps=18,seed=1212,episodes=1,cameras=2,
        preflight=str(dest),source_sha256=digest(dest/'scenes-for-training.json'),
        nodes=[dict(manifest=str(manifest),sha256=digest(manifest),run=str(dest/'run'))]))
    save_json(dest/'reuse.json',dict(front=proof['video_sha256'],generated=['CAM_R0'],reused=['CAM_F0']))
    register('phase3-sign-02','reserve',[episode],'复用已生成的正确前视，只补侧视，提前检查禁令牌对象跨视角能否保持')
    print('CORRECTED_FRONT_REUSED')
if __name__=='__main__':main()

