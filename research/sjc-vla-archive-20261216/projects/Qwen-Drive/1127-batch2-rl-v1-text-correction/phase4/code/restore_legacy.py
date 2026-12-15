"""Certify a specialist-reviewed previous alternative, or provide a new official-replay route."""
from pathlib import Path
import time
from state import DATA,WORK3,SEEDS,MAIN_SEED,case,read,write,original,exclusive
from criteria import evaluate,style
from summary import select,allowed_review_option
from verify import endpoint,turn_trace
from legacy_core import CORE_ELIGIBLE

def check(t,ruling,frozen,oldindex,history):
    p=Path(ruling['path']); prior=read(Path(frozen[t]['review'])); c=case(t)
    _,opts,*_=select(t,prior,history)
    chosen=next((v for v in opts if Path(v['path']).resolve()==p.resolve() and v['accepted'] and allowed_review_option(v,prior)),None)
    assert chosen and ruling.get('evidence') and ruling.get('by_seed'),t
    fmt=chosen['format']; met={};positions={}; hashes={};turns=None
    for s in SEEDS:
        k=str(s);b=original(c,s)
        if fmt=='v1':
            n=read(p/f'{s}.inference.json');m=read(p/f'{s}.score.json')['metrics']
        else:
            n=read(p/'inference.json')['runs'][k]
            m=read(p/'scoring.json')[k]['metrics'] if fmt=='v3' else read(p/'score.json')['runs'][k]['metrics']
        assert n['reasoning']==ruling['corrected'] and b['reasoning']==ruling['original']
        assert n['action_seed']==s and n['submitted_trajectory']==n['native_trajectory'][4:40:5]
        assert all(b[f]==n[f] for f in ('expert_noise_sha256','processed_input_sha256','turn_ending_token_ids'))
        assert b['assistant_text'][:-len(b['reasoning'])]==n['assistant_text'][:-len(n['reasoning'])]
        ts={'original':turn_trace(b),'corrected':turn_trace(n)}
        if turns is None:turns=ts
        else:assert turns==ts
        positions[k]={'original':endpoint(b),'corrected':endpoint(n)}; met[k]=m
        hashes[k]={'input':n['processed_input_sha256'],'noise':n['expert_noise_sha256']}
    v=evaluate(met,c['scores']);assert v['accepted'] and abs(v['mean']-chosen['mean'])<1e-12
    sh=chosen['style']; matched=sh['token_delta']==sh['sentence_delta']==0 and sh['same_anchor'];trip=v['above70']==3
    ref=str(DATA/'legacy-adjudication'/f'{t}.json')
    sel={k:chosen[k] for k in ('path','format','mean','scores','style')}
    pair=dict(label=frozen[t]['label'],baseline=c['predictions'],baseline_scores=c['scores'],chosen=sel,three_seeds_70=trip,matched_for_intervention=matched,
              review=ref,execution_review=ref,execution_alignment=ruling['verdict'])
    replay=dict(positions=positions,baseline=c['predictions'],corrected_path=str(p),format=fmt,baseline_scores=c['scores'],corrected_scores=met,mean=v['mean'],
                length_and_anchor_matched=matched,turns=turns,per_seed_sha256=hashes,three_seeds_70=trip,execution_alignment=ruling['verdict'],execution_review=ref)
    return {'eligible':True,'pair':pair,'replay':replay}

def main():
    frozen=read(WORK3/'accepted-pairs.json');hist=read(WORK3/'history.json')
    base={v['token']:v for v in read(WORK3/'acceptance.json')['rows']}
    while True:
        roster=read(DATA/'roster.json'); added=[]
        for f in (DATA/'core-audit').glob('*.json'):
            t=f.stem;core=read(f)
            if core['verdict'] in CORE_ELIGIBLE:continue
            dest=DATA/'legacy-restored'/f'{t}.json';adj=DATA/'legacy-adjudication'/f'{t}.json'
            if adj.exists() and (not dest.exists() or adj.stat().st_mtime_ns>dest.stat().st_mtime_ns):
                r=read(adj)
                v=check(t,r,frozen,None,hist) if r['verdict'] in CORE_ELIGIBLE else {'eligible':False,'verdict':r['verdict']}
                write(dest,v)
            if t not in roster and not (dest.exists() and read(dest).get('eligible')):
                row=base[t];roster[t]={'group':row['group'],'prior_review':row['evidence'],'prior_attempts':row['new_attempts'],
                     'historical_texts':[v['style']['corrected'] for v in hist.get(t,{}).get('options',[])],'best_safe_mean':row['best_safe_mean'],'old_zero':row['old'],
                     'label':row['label'],'reason_reopened':'core action needs affirmative execution evidence','core_review':str(f)}
                added.append(t)
        if added:write(DATA/'roster.json',roster);print('reopened',added,flush=True)
        if (DATA/'target-reached').exists() or (DATA/'end-core').exists():break
        time.sleep(18)
if __name__=='__main__':
    with exclusive(DATA/'restore.lock',wait=True):main()
