"""Publish the running verified scene checkpoint while keeping phase three frozen."""
from functools import lru_cache
from collections import Counter
from pathlib import Path
import time,sys
from state import DATA,WORK3,SEEDS,MAIN_SEED,read,write,case,original,exclusive
from criteria import evaluate,style
from summary import changes
from verify import endpoint,turn_trace
from legacy_core import CORE_ELIGIBLE,legacy_sets
@lru_cache(maxsize=1)
def roster():
    return read(DATA/'roster.json')

def preference(pair):
    chosen=pair['chosen']
    return (*changes(chosen),chosen['path'])

def verify(t,p,qa):
    assert qa['token']==t and Path(qa['path']).resolve()==p.resolve() and qa['verdict']=='supported'
    c=case(t);scores=read(p/'scoring.json');d=read(p/'decision.json');runs=read(p/'inference.json')['runs'];q=read(p/'request.json')
    gate=evaluate({k:r['metrics'] for k,r in scores.items()},c['scores'])
    assert gate['accepted'] and all(d[k]==v for k,v in gate.items())
    positions={};hashes={};turns=None
    for s in SEEDS:
        k=str(s);b=original(c,s);n=runs[k]
        assert b['processed_input_sha256']==n['processed_input_sha256'] and b['expert_noise_sha256']==n['expert_noise_sha256']
        assert n['turn_ending_token_ids']==b['turn_ending_token_ids'] and n['action_seed']==s
        assert b['reasoning']==qa['original'] and n['reasoning']==qa['corrected']==q['proposal']['text']!=b['reasoning']
        assert q['text']==n['assistant_text'] and n['assistant_text'][:-len(n['reasoning'])]==b['assistant_text'][:-len(b['reasoning'])]
        assert n['submitted_trajectory']==n['native_trajectory'][4:40:5] and len(n['native_trajectory'])==50
        pair={'original':turn_trace(b),'corrected':turn_trace(n)}
        if turns is None:turns=pair
        else:assert turns==pair
        positions[k]={'original':endpoint(b),'corrected':endpoint(n)}
        hashes[k]={'input':n['processed_input_sha256'],'noise':n['expert_noise_sha256']}
    sh=style(original(c),runs[str(MAIN_SEED)])
    assert sh==d['style']
    ck={'path':str(p),'format':'v4','mean':gate['mean'],'scores':gate['scores'],'style':sh}
    matched=sh['token_delta']==0 and sh['sentence_delta']==0 and sh['same_anchor']
    unanimous=gate['above70']==3
    record=roster()[t]
    label=record['label'] if 'label' in record else read(Path(record['prior_review']))['label']
    rec={'label':label,
         'baseline':c['predictions'],'baseline_scores':c['scores'],'chosen':ck,'three_seeds_70':unanimous,'matched_for_intervention':matched,
         'review':str(DATA/'audit'/t/f'{p.name}.json')}
    replay={'positions':positions,'baseline':c['predictions'],'corrected_path':str(p),'format':'v4','baseline_scores':c['scores'],'corrected_scores':gate['scores'],
            'mean':gate['mean'],'length_and_anchor_matched':matched,'turns':turns,'per_seed_sha256':hashes,'three_seeds_70':unanimous}
    return rec,replay

def refresh(state):
    log=DATA/'service.log'
    with log.open('rb') as f:
        f.seek(state['offset'])
        while True:
            line=f.readline()
            if not line or not line.endswith(b'\n'):break
            state['offset']=f.tell()
            s=line.decode(errors='replace').strip()
            if not s.startswith(str(DATA/'jobs')+'/'):continue
            p=Path(s); key=f'{p.parent.name}/{p.name}'
            if key in state['runs']:continue
            decision=read(p/'decision.json')
            state['runs'][key]={'accepted':decision['accepted'],'mean':decision['mean'],'safe':decision['safe']}
    positive=[k for k,v in state['runs'].items() if v['accepted']]
    for k in positive:
        t,n=k.split('/')
        a=DATA/'audit'/t/f'{n}.json'
        if not a.exists():continue
        when=a.stat().st_mtime_ns
        if state['audit'].get(k,{}).get('mtime')==when and 'execution_alignment' in state['audit'].get(k,{}):continue
        qa=read(a); verdict=qa['verdict'];assert verdict in ('supported','exclude')
        v={'verdict':verdict,'mtime':when,'execution_alignment':qa.get('execution_alignment','not_yet_reviewed')}
        if verdict=='supported':
            rec,replay=verify(t,DATA/'jobs'/k,qa)
            rec['execution_alignment']=replay['execution_alignment']=v['execution_alignment']
            v.update(pair=rec,replay=replay)
        state['audit'][k]=v
    old,idx,hold,unreviewed=legacy_sets()
    new={}
    for k,v in state['audit'].items():
        if v['verdict']!='supported' or v['execution_alignment'] not in CORE_ELIGIBLE:continue
        t=k.split('/')[0]
        if t in old:continue
        if t not in new or preference(v['pair'])<preference(new[t]['pair']):new[t]=v
    pairs={**old,**{k:v['pair'] for k,v in new.items()}}
    statuses=Counter(v['verdict'] for v in state['audit'].values())
    nums={k.split('/')[0] for k in positive}
    goal=read(DATA/"policy.json")["target_unique_scenes"]
    status=dict(initial=91,old_core_eligible=len(old),old_core_pending=len(unreviewed),old_preferred_held=len(hold),old_replaced=sum(t in old for t in hold),goal=goal,verified=len(pairs),new_verified=len(new),numeric_positive_scenes=len(nums),
                scored=len(state['runs']),scenes_tested=len({k.split('/')[0] for k in state['runs']}),
                numeric_positive_versions=len(positive),audit=statuses,pending_semantic=len(positive)-len(state['audit']),
                exact_style=sum(p['matched_for_intervention'] for p in pairs.values()),new_tokens=list(new))
    write(DATA/'status.json',status);write(DATA/'ledger-state.json',state)
    write(DATA/'held-out.json',{'old':hold,'old_pending':unreviewed,'new':{k:{'verdict':v['verdict'],'execution_alignment':v['execution_alignment']} for k,v in state['audit'].items() if v['verdict']!='supported' or v['execution_alignment'] not in CORE_ELIGIBLE}})
    selection={t:(z['chosen']['path'],z['execution_alignment']) for t,z in pairs.items()}
    selection={t:list(val) for t,val in selection.items()}
    if state.get('selected_paths')!=selection or not (DATA/'replay-index.json').exists():
        write(DATA/'accepted-pairs.json',pairs);write(DATA/'replay-index.json',{**idx,**{k:v['replay'] for k,v in new.items()}})
        state['selected_paths']=selection
        write(DATA/'ledger-state.json',state)
    if len(pairs)>=goal:(DATA/'target-reached').touch()
    return status
if __name__=='__main__':
    with exclusive(DATA/'ledger.lock',wait=True):
        state=read(DATA/'ledger-state.json') if (DATA/'ledger-state.json').exists() else {'offset':0,'runs':{},'audit':{}}
        while True:
            status=refresh(state)
            if '--watch' not in sys.argv or (DATA/'end-ledger').exists():break
            time.sleep(18)
        print({k:v for k,v in status.items() if k!='new_tokens'})
