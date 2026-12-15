"""Assemble the nCoC index only from backed data. A sample run exercises the same loader path."""
import argparse,pickle,subprocess
from collections import defaultdict
import numpy as np
from common import *
from mixture import sampling

BASE_INDEX=TASK.parent.parent/'Alpamayo/1127-batch4-edge-navsim-posttraining/work/index'
RELEASE=ROOT/'release'
def overlap(rows):
    train={r[0] for r in read(BASE_INDEX/'TRAIN.json')}
    tune={r[0] for r in read(BASE_INDEX/'TUNE.json')}
    tokens={r['token'] for r in rows}
    if tokens&tune:raise ValueError('Reserved tuning sample')
    if len(tokens)!=len(rows):raise ValueError('Conflicting input supervision')
    prior=[r for r in rows if r['token'] in train]
    return dict(original_train_size=len(train),tune_overlap=0,
                exact_train_source_tokens=len(prior),new_decision_tokens=len(rows)-len(prior),
                by_source=Counter(r['stage3_source'] for r in prior),
                mask_if_base_replayed=sorted(r['token'] for r in prior),
                note='Mask the corresponding base tokens if also replaying TRAIN. Do not count existing real observations as new.')

def assembled(source):
    receipt=read(source/'assembly.json');manifest=read(source/'manifest.json')
    if (receipt['status']!='PASS' or receipt['accepted']!=len(manifest) or
        [r['row'] for r in manifest]!=read(source/'TRAIN.json') or len({r['sample_id'] for r in manifest})!=len(manifest)):
        raise ValueError('Index does not match assembly receipt')
    return {r['sample_id']:r for r in manifest}

def publish(real,edits,items,out):
    out.mkdir(parents=True,exist_ok=True)
    sources=[assembled(s) for s in [real,edits]]
    labels=[];groups=defaultdict(list)
    for r in items:
        key=r['sample_id'];wm=bool(r['actors'])
        item=sources[int(wm)][key]
        token,log,idx=item['row']
        if token!=r['token'] or r['event']['kind']!=item['category']:raise ValueError(key)
        if wm and not any(view['model_generated'] for view in item['views'].values()):
            raise ValueError('Unedited input in WM source')
        groups[edits if wm else real,log].append((r,idx))
        labels.append(dict(sample_id=key,row=item['row'],source=r['stage3_source'],category=item['category'],world_model=wm))
    for (src,log),members in groups.items():
        for suffix in ['inputs','targets']:
            name=f'{log}.{suffix}.pkl'
            origin=src/name
            if not (out/name).is_symlink():(out/name).symlink_to(origin.resolve(strict=True))
            if not origin.samefile(out/name):raise ValueError(name)
        payload=pickle.loads((out/(log+'.targets.pkl')).read_bytes())
        for r,k in members:
            if not np.allclose(payload[k][1],r['poses_local'],atol=.0001):raise ValueError('Wrong trajectory '+r['sample_id'])
    save_json(out/'TRAIN.json',[r['row'] for r in labels])
    save_json(out/'manifest.json',labels)
    save_json(out/'assembly.json',dict(status='PASS',accepted=len(items),world_model=sum(r['world_model'] for r in labels)))

def representatives(data,edited):
    real={};relabeled={}
    for r in data:
        if r['actors']:continue
        part=real if r['stage3_source']=='real' else relabeled
        part.setdefault(r['event']['kind'],r)
    allowed=assembled(edited)
    selected=[r for r in data if r['sample_id'] in allowed]
    return selected+list(real.values())+list(relabeled.values())[:6]

def verify_qa(render_root,good):
    """Require a matching review record. Scores only flag risk and cannot approve an edit."""
    triage=read(render_root/'semantic.json')
    if (digest(render_root/'labels.json')!=triage['selection_sha256'] or
        str((render_root/'collected').resolve(strict=True))!=triage['render']):
        raise ValueError('Different render cohort in semantic review')
    scope={r['sample_id']:r['status'] for r in triage['items']}
    if len(scope)!=len(triage['items']) or set(scope)!={r['sample_id'] for r in read(render_root/'labels.json')}:
        raise ValueError('Missing visual evidence')
    audited=read(render_root/'visual-overrides.json') if (render_root/'visual-overrides.json').exists() else {}
    for key in good:
        if scope[key]=='NO_ALERT':continue
        note=audited.get(key,{})
        if not note.get('confirmed_visible') or not note.get('reason') or not note.get('montage_sha256'):
            raise ValueError('Visual review required for '+key)
        if digest(render_root/'review'/(key+'.jpg'))!=note['montage_sha256']:
            raise ValueError('Changed reviewed image for '+key)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--approved',type=Path,help='Post-render visual QA IDs. Without this option only a small CPU decoder sample is built.')
    a=parser.parse_args()
    verification=read(REC/'offline.json')
    if verification['status']!='OFFLINE_INPUTS_VERIFIED':raise ValueError('Unverified inputs')
    for path,expected in verification['digest'].items():
        if digest(TASK/path)!=expected:raise ValueError(path)
    data=list(lines(RELEASE/'combined.jsonl'))
    save_json(RELEASE/'overlap.json',overlap(data))
    real=RELEASE/'real-index'
    if a.approved:
        selected=read(a.approved)
        if not isinstance(selected,list) or not selected or len(selected)!=len(set(selected)):raise ValueError('Provide reviewed WM sample IDs')
        good=set(selected)
        if not good.issubset({r['sample_id'] for r in data if r['actors']}):raise ValueError('Unknown input in QA')
        edited=ROOT/read(RELEASE/'preparation.json')['render_folder']/'train/index'
        if read(edited.parent.parent/'loader.json')['status']!='PASS':raise ValueError('Unverified render index')
        verify_qa(edited.parent.parent,good)
        chosen=[r for r in data if not r['actors'] or r['sample_id'] in good]
        out=ROOT/('approved-'+digest(a.approved)[:12])
    else:
        edited=ROOT/'existing-smoke/train/index'
        chosen=representatives(data,edited)
        out=ROOT/'combined-check'
        if not any(r['actors'] for r in chosen):raise ValueError('No smoke overlaps final allocation')
    publish(real,edited,chosen,out/'index')
    save_json(out/'overlap.json',overlap(chosen))
    if a.approved:
        from draws import preview
        sampling(chosen,out)
        preview(out,out/'index')
    subprocess.run(['bash','code/run.sh','verify_index',str(out/'index'),str(out/'loader.json'),'--workers','1'],cwd=TASK,check=True)
    scope=dict(status='DECODER_PASS',is_sample=not bool(a.approved),actual_training=False,examples=len(chosen),
               categories=len({r['event']['kind'] for r in chosen}),by_source=Counter(r['stage3_source'] for r in chosen),
               manifest_sha256=digest(out/'index/manifest.json'),sample_ids=[r['sample_id'] for r in chosen])
    save_json(out/'receipt.json',scope)
    if not a.approved:save_json(REC/'mixed-decoder.json',scope)
    print('MIXED_VERIFIED',len(chosen),scope['by_source'])
if __name__=='__main__':main()
