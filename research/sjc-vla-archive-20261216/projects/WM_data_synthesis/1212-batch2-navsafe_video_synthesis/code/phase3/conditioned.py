"""Freeze a new render preview with the checked construction references; retain the first version."""
from common import *
from editpack import plans,filtered,preflight,verify_assets,episodes
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import shutil

def update(row,reference):
    if 'source_frames' not in row:raise ValueError('Reference cropping needs calibrated frames')
    selected={r['category'] for r in row['objects']}
    foreground=row['sample_id'].endswith('--CAM_F0')
    prompt=reference['global_caption']
    if selected!={'traffic_cone','barrier'}:
        parts=['A driving camera records temporary street maintenance.']
        if 'barrier' in selected:parts.append('A bright orange plastic roadworks barricade with open vertical slots and white reflective rectangles is fixed to the pavement.')
        if 'traffic_cone' in selected:parts.append('An upright orange traffic cone with white bands stands on the asphalt.')
        if 'pedestrian' in selected:parts.append('A road worker wears high visibility work clothes.')
        prompt=' '.join(parts)+' The road markings and surrounding street stay unchanged.'
    if not foreground:prompt=prompt.replace('A forward facing dashcam slowly approaches','A side view from a moving vehicle shows').replace('faces the dashcam','stands on the pavement')
    row['global_caption']=prompt
    targets={r['category']:r for r in reference['objects']}
    for obj in row['objects']:
        t=targets.get(obj['category'])
        if not t:continue
        if t['reference_sha256']!=obj['reference_sha256']:raise ValueError('Mismatched source image')
        obj['reference_crop_xyxy']=t['reference_crop_xyxy']
        caption=t['caption']
        if not foreground:caption=caption.replace('The front face is broadside to the approaching camera. ','')
        if 'barrier' not in selected:caption=caption.replace(' beside the roadworks barrier','')
        obj['caption']=caption

def main():
    original=ROOT/'formal';dest=ROOT/'conditioned';full=dest/'combined'
    source=original/'combined'
    review=read(REC/'dsw-retry.json')
    if review['status']!='TARGETS_VISIBLE_IN_REVIEW':raise ValueError('Expected reviewed new instructions')
    trial,=lines(ROOT/'workzone/episodes.jsonl')
    reference,=trial['cameras']
    full.mkdir(exist_ok=True,parents=True)
    for file in ['edits.jsonl','selection.json','visibility-merged.json','combined/scenes-for-training.json',
                 'combined/appearance-assignments.json','combined/anchor-split/anchor-plan.json']:
        (dest/file).parent.mkdir(exist_ok=True,parents=True)
        if not (dest/file).exists():shutil.copyfile(original/file,dest/file)
        if digest(dest/file)!=digest(original/file):raise ValueError(file)
    rows=list(lines(source/'camera-edits.jsonl'));modified=[];views=Counter()
    for row in rows:
        if row['sample_id'].startswith('I-2-'):
            update(row,reference);modified.append(row)
            views[row['sample_id'].split('--')[-1]]+=1
    ids={r['sample_id'].split('--')[0] for r in modified}
    previous=read(original/'inputs-ready.json')
    if len(ids)!=previous['by_category']['I-2']:raise ValueError('Partial I-2 coverage')
    emit(full/'camera-edits.jsonl',rows)
    preflight(modified)
    with ThreadPoolExecutor(4) as pool:masks=sum(pool.map(verify_assets,modified))
    jobs=list(episodes(full))
    if len(jobs)!=previous['episodes'] or len(rows)!=previous['cameras']:raise ValueError('Coverage changed')
    base=read(original/'collect.json')
    allkeys={j['sample_id'] for j in jobs}
    smoke={r['sample_id'] for r in lines(original/'smoke/node-000.jsonl')}
    if not smoke&ids or len(smoke)!=16:raise ValueError('Lost construction smoke test')
    nodes=[]
    for name,keys,n in [('smoke',smoke,1),('remaining',allkeys-smoke,3)]:
        inp=dest/(name+'-inputs')
        filtered(full,inp,keys)
        plan=plans(inp,dest/name,n,'phase3-condition-v2-'+name)
        if plan['submitted'] or plan['episodes']!=len(keys):raise ValueError(name)
        nodes.extend(plan['nodes'])
    updated=dict(base,nodes=nodes,preflight=str(full))
    save_json(dest/'collect.json',updated)
    receipt=dict(previous,collection=str(dest/'collect.json'),updated_views=views,updated_cases=len(ids),
        changed_masks=0,checked_again=masks,trial=str(REC/'dsw-retry.json'),trial_scope='one front wide camera, barrier and cone only')
    save_json(dest/'inputs-ready.json',receipt)
    release=ROOT/'release'
    if not (original/'initial-offline.json').exists():shutil.copyfile(REC/'offline.json',original/'initial-offline.json')
    sample=read(release/'preparation.json')
    save_json(release/'preparation.json',dict(sample,render_folder='conditioned'))
    print('UPDATED',len(ids),len(modified),views,'masks',masks)
if __name__=='__main__':main()
