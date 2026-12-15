"""Small corrective trial of a weak sign insertion, isolated from the running smoke."""
from common import *
from batch_edits import freeze
from budget import register
def main():
    p=ROOT/'sign-trial';p.mkdir(exist_ok=True)
    source=next(r for r in lines(ROOT/'dlc-run/smoke/node-000.jsonl') if r['sample_id'].startswith('V-8-'))
    e=dict(source,cameras=[c for c in source['cameras'] if c['sample_id'].endswith('--CAM_F0')])
    if len(e['cameras'])!=1:raise ValueError('Expected front-only corrective test')
    e['anchor_cameras']={o['track_id']:'CAM_F0' for o in e['cameras'][0]['objects']}
    camera=e['cameras'][0]
    camera['global_caption']=('A realistic forward-facing dashcam approaches an urban street junction. '
      'A clear white rectangular traffic sign is mounted at eye height on a narrow metal post next to the road. '
      'The sign has a large black U-shaped turning arrow inside a thick red circle with a diagonal red slash, indicating no U turn. '
      'The printed red prohibition symbol faces the approaching dashcam. It stays fixed upright in one place as the camera moves closer.')
    for o in camera['objects']:
        o['caption']=('One upright no U-turn traffic sign, white square board with a black U-shaped arrow and a bold red circle '
          'crossed by a diagonal red stripe. Mount the board high on a slender grey metal post. '
          'The sign face is visible to the approaching dashcam. Keep the red printed symbol clearly visible and stationary.')
    manifest=p/'episodes.jsonl';freeze(manifest,[e])
    case=next(r for r in read(ROOT/'conditioned/smoke-inputs/scenes-for-training.json') if r['sample_id']==e['sample_id'])
    save_json(p/'selected.json',[case])
    save_json(p/'scenes-for-training.json',[case])
    save_json(p/'plan.json',dict(status='DSW_CORRECTIVE_TRIAL',submitted=False,steps=18,seed=1212,episodes=1,cameras=1,
        preflight=str(p),source_sha256=digest(p/'scenes-for-training.json'),
        nodes=[dict(manifest=str(manifest),sha256=digest(manifest),run=str(p/'run'))]))
    register('phase3-sign-01','reserve',[e],'主冒烟的禁令牌符号不清楚，对同一底片试验更明确的全局与对象说明')
    print('SIGN_TRIAL_READY')
if __name__=='__main__':main()

