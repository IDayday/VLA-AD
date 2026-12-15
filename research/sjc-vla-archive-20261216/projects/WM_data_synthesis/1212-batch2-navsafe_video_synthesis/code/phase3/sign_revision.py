"""Keep the successful trial clips and replace the weak sign clip in formal generation."""
import shutil
from common import *
from editpack import filtered,preflight,verify_assets
from batch_edits import episodes
from launch import make,DEPLOY,GROUP,PRIORITY
from concurrent.futures import ThreadPoolExecutor

def main():
    source=ROOT/'conditioned/combined'
    dest=DEPLOY/'revised-inputs'
    original=next(r for r in lines(DEPLOY/'smoke/node-000.jsonl') if r['sample_id'].startswith('V-8-'))
    key=original['sample_id']
    trial,=lines(ROOT/'sign-trial/episodes.jsonl')
    ref,=trial['cameras']
    proof=read(ROOT/'sign-trial/visual.json')
    if proof['status']!='FRONT_TARGET_VISIBLE' or proof['sample_id']!=key:raise ValueError('Unreviewed corrected instructions')
    if digest(ROOT/'sign-trial/early/V-8.jpg')!=proof['montage_sha256']:raise ValueError('Changed review sheet')
    dest.mkdir(exist_ok=True,parents=True)
    for name in ['scenes-for-training.json','appearance-assignments.json','anchor-split/anchor-plan.json']:
        (dest/name).parent.mkdir(exist_ok=True,parents=True)
        if not (dest/name).exists():shutil.copyfile(source/name,dest/name)
        if digest(dest/name)!=digest(source/name):raise ValueError('Changed case geometry')
    rows=list(lines(source/'camera-edits.jsonl'));changed=[]
    for row in rows:
        if not row['sample_id'].startswith('V-8-'):continue
        primary=row['sample_id'].endswith('--CAM_F0')
        if len(row['objects'])!=1 or row['objects'][0]['reference_sha256']!=ref['objects'][0]['reference_sha256']:
            raise ValueError('Sign reference differs from the tested one')
        prompt=ref['global_caption'];caption=ref['objects'][0]['caption']
        if not primary:
            prompt=prompt.replace('A realistic forward-facing dashcam approaches an urban street junction.',
                'A realistic side-facing driving camera passes an urban street junction.')
            prompt=prompt.replace('The printed red prohibition symbol faces the approaching dashcam. ','')
            prompt=prompt.replace('as the camera moves closer.','as the camera moves past.')
            caption=caption.replace('The sign face is visible to the approaching dashcam. ','')
        row['global_caption']=prompt;row['objects'][0]['caption']=caption;changed.append(row)
    emit(dest/'camera-edits.jsonl',rows)
    preflight(changed)
    with ThreadPoolExecutor(4) as pool:checked=sum(pool.map(verify_assets,changed))
    all_ids={r['sample_id'] for r in read(dest/'scenes-for-training.json')}
    tested={r['sample_id'] for r in lines(DEPLOY/'smoke/node-000.jsonl')}-{key}
    selection=all_ids-tested
    filtered(dest,DEPLOY/'formal-inputs-v2',selection)
    jobs=list(episodes(DEPLOY/'formal-inputs-v2'))
    if len(jobs)!=4059 or key not in selection:raise ValueError('Wrong formal coverage')
    caps=[2030,2029];groups=[[],[]];loads=[0,0]
    for ep in jobs:
        i=min((i for i in range(2) if len(groups[i])<caps[i]),key=lambda i:(loads[i],len(groups[i]),i))
        groups[i].append(ep);loads[i]+=len(ep['cameras'])
    plan=make(groups,DEPLOY/'batch2-v2',DEPLOY/'formal-inputs-v2','batch2-v2')
    prior=read(DEPLOY/'smoke/plan.json');node,=prior['nodes']
    # Collection excludes the discarded old sign episode. Every retained render
    # keeps its original frozen rank manifest and complete proof.
    retained=[r for r in lines(node['manifest']) if r['sample_id']!=key]
    from batch_edits import freeze
    manifest=DEPLOY/'smoke-retained.jsonl';freeze(manifest,retained)
    retained_node=dict(node,manifest=str(manifest),sha256=digest(manifest),episodes=15,cameras=30)
    combined=dict(plan,nodes=[retained_node,*plan['nodes']],episodes=4074,cameras=5869,
        preflight=str(dest),source_sha256=digest(dest/'scenes-for-training.json'))
    save_json(DEPLOY/'collect-revised.json',combined)
    sched=read(DEPLOY/'schedule.json')
    save_json(DEPLOY/'schedule.json',dict(sched,formal=caps,formal_cameras=loads,
        formal_plan=str(DEPLOY/'batch2-v2/plan.json'),retained_smoke=15,retry_from_smoke=[key],
        trial_count=16,total_unique=4074,submitted=False,collection=str(DEPLOY/'collect-revised.json')))
    save_json(DEPLOY/'revision.json',dict(changed_cases=len({r['sample_id'].split('--')[0] for r in changed}),
        changed_cameras=len(changed),checked_masks=checked,retry=[key],trial_review=proof,source=str(dest),
        trial_steps=18,formal_steps=30,side_view_recipe_not_yet_rendered=True))
    print('SIGN_REVISION',len(changed),caps,loads,key)
if __name__=='__main__':main()

