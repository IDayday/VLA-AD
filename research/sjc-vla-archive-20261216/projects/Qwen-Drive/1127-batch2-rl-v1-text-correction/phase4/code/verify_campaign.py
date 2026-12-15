"""Independent final verification from source scores, actual jobs and independent rulings."""
import csv,gzip
from decimal import Decimal
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from statistics import mean,median
from state import DATA,WORK3,read,write,SEEDS,case,original
from criteria import evaluate
from legacy_core import CORE_ELIGIBLE,legacy_sets
from ledger import verify,preference
from summary import changes
from verify import endpoint
from common import FORMAL

def source_population():
    aggregate=Counter()
    requested=set(read(WORK3/'population.json')['tokens'])
    baseline={t:case(t)['scores'] for t in requested}
    for seed in SEEDS:
        with gzip.open(FORMAL/f'nav-score/v1-train/v1-TRAIN/summary/rl-{seed}.csv.gz','rt') as stream:
            seen=set()
            for row in csv.DictReader(stream):
                assert row['model']=='rl' and int(row['seed'])==seed and row['token'] not in seen
                seen.add(row['token']);aggregate[row['token']]+=Decimal(row['score'])
                if row['token'] in baseline:
                    expected=baseline[row['token']][str(seed)]
                    assert all(float(row[m])==v for m,v in expected.items()),(row['token'],seed)
            assert len(seen)==85813
    low={t for t,v in aggregate.items() if v<Decimal('2.10')}
    assert len(low)==722 and low==set(read(WORK3/'population.json')['tokens'])
    return low
def verify_legacy(t,p,r):
    directory=Path(p['chosen']['path']);fmt=p['chosen']['format'];c=case(t);m={}
    assert p['execution_alignment'] in CORE_ELIGIBLE and Path(p['execution_review']).exists()
    for seed in SEEDS:
        k=str(seed);o=original(c,seed)
        if fmt=='v1':
            n=read(directory/f'{seed}.inference.json');ms=read(directory/f'{seed}.score.json')['metrics']
        else:
            n=read(directory/'inference.json')['runs'][k]
            ms=read(directory/'scoring.json')[k]['metrics'] if fmt=='v3' else read(directory/'score.json')['runs'][k]['metrics']
        m[k]=ms
        assert n['action_seed']==seed and n['submitted_trajectory']==n['native_trajectory'][4:40:5]
        for f in ('turn_ending_token_ids','expert_noise_sha256','processed_input_sha256'):assert o[f]==n[f]
        for f in ('assistant_text','closed_assistant_token_ids','mrope_anchor'):assert r['turns']['original'][f]==o[f] and r['turns']['corrected'][f]==n[f]
        assert n['reasoning']==p['chosen']['style']['corrected'] and o['reasoning']==p['chosen']['style']['original']
        assert r['positions'][k]=={'original':endpoint(o),'corrected':endpoint(n)}
    v=evaluate(m,c['scores']);assert v['accepted'] and abs(v['mean']-p['chosen']['mean'])<1e-10
def main(final=False):
    population=source_population()
    original=read(WORK3/'acceptance.json');labels={x['token']:x['label'] for x in original['rows']}
    target={t for t in population if labels[t] in ('A1','A2')};assert len(target)==457
    prior,idx,hold,pending=legacy_sets();assert not pending
    for t,p in prior.items():verify_legacy(t,p,idx[t])
    closeout=read(DATA/'closeout.json') if (DATA/'closeout.json').exists() else {}
    deferred=set(closeout.get('deferred_before_inference',[]))
    def inspect_scene(directory):
        t=directory.name;assert t in target
        baseline=case(t)['scores']
        selected=None;completed=0;numeric=0;unjudged=[];withheld=Counter();skipped=set()
        for job in directory.glob('*/request.json'):
            d=job.parent;k=f'{t}/{d.name}';path=d/'decision.json'
            if not path.exists():
                if final:
                    assert k in deferred and read(d/'deferred.json')['status']=='deferred_at_target_before_inference',d
                    assert not any((d/n).exists() for n in ('inference.json','scoring.json','error.json')),d
                    skipped.add(k)
                continue
            assert k not in deferred,k
            scores=read(d/'scoring.json');decision=read(path)
            gate=evaluate({s:x['metrics'] for s,x in scores.items()},baseline)
            assert all(decision[k]==v for k,v in gate.items()),d
            completed+=1
            if not gate['accepted']:continue
            numeric+=1;f=DATA/'audit'/t/f'{d.name}.json'
            if not f.exists():unjudged.append(str(d));continue
            qa=read(f)
            if qa['verdict']!='supported' or qa.get('execution_alignment') not in CORE_ELIGIBLE:
                withheld[(qa['verdict'],qa.get('execution_alignment','pending'))]+=1;continue
            p,_=verify(t,d,qa)
            if t not in prior and (selected is None or preference(p)<preference(selected)):selected=p
        return t,selected,completed,numeric,unjudged,withheld,skipped
    selected={};runs=0;numeric=0;unjudged=[];withheld=Counter();skipped=set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for t,p,n,h,u,w,k in pool.map(inspect_scene,[d for d in (DATA/'jobs').iterdir() if d.is_dir()]):
            if p is not None:selected[t]=p
            runs+=n;numeric+=h;unjudged.extend(u);withheld.update(w);skipped.update(k)
    if final:
        assert closeout.get('service_lock_acquired') and skipped==deferred
        assert runs==closeout['formal_scored']
    returned=read(DATA/'accepted-pairs.json'); replay=read(DATA/'replay-index.json')
    assert set(returned)==set(replay)==set(prior)|set(selected)
    for t,p in {**prior,**selected}.items():
        assert returned[t]['chosen']==p['chosen'] and returned[t]['execution_alignment'] in CORE_ELIGIBLE
        if t in prior:
            assert returned[t]==p and replay[t]==idx[t],t
        else:
            qa=read(Path(p['review']));pair,trace=verify(t,Path(p['chosen']['path']),qa)
            pair['execution_alignment']=trace['execution_alignment']=qa['execution_alignment']
            assert returned[t]==pair and replay[t]==trace,t
    if final:
        assert len(returned)>=read(DATA/'policy.json')['target_unique_scenes'] and not unjudged and not list((DATA/'incoming').glob('*.json'))
        for t,p in returned.items():
            if p['execution_alignment']!='partial_aligned':continue
            if p['chosen']['format']=='v4':
                assert read(Path(p['review'])).get('window_rule_checked') is True,t
            elif p.get('window_review'):
                w=read(Path(p['window_review']))
                assert w['verdict'] in ('supported','partial_aligned') and w['by_seed'],t
            else:
                audit=Path(p['execution_review']);assert audit.parent.name=='legacy-adjudication' and read(audit)['by_seed'],t
    means=[p['chosen']['mean']*100 for p in returned.values()]
    before=[mean(v['score'] for v in p['baseline_scores'].values())*100 for p in returned.values()]
    origzero={x['token'] for x in original['rows'] if x['old']}
    report={'verified':len(returned),'goal':read(DATA/'policy.json')['target_unique_scenes'],'formal_request_decisions_verified':runs,'positive_numerical_versions':numeric,'pending_numerical_audits':len(unjudged),'deferred_before_inference':len(skipped),
        'target_cohort':len(target),'low_population':len(population),'population_labels':Counter(labels[t] for t in population),'source_primary_records_per_seed':85813,'legacy_eligible':len(prior),
        'legacy_preferred_held':len(hold),'legacy_eligible_after_reconsideration':sum(t in prior for t in hold),
        'new_authoritatively_verified':len(selected),'new_replacements_for_held_legacy':len(set(selected)&set(hold)),
        'labels':Counter(labels[t] for t in returned),'zero_vs_positive':{'zero':len(set(returned)&origzero),'positive':len(set(returned)-origzero)},
        'execution_alignment':Counter(p['execution_alignment'] for p in returned.values()),'three_seeds_70':sum(p['three_seeds_70'] for p in returned.values()),
        'unique_driving_logs':len({case(t)['query']['log_name'] for t in returned}),
        'same_sentences':sum(p['chosen']['style']['sentence_delta']==0 for p in returned.values()),'near_two_tokens':sum(abs(p['chosen']['style']['token_delta'])<=2 for p in returned.values()),
        'median_absolute_token_delta':median(abs(p['chosen']['style']['token_delta']) for p in returned.values()),
        'gained_two_or_more_sentences':sum(p['chosen']['style']['sentence_delta']>=2 for p in returned.values()),
        'exact_sentence_token_anchor':sum(p['matched_for_intervention'] for p in returned.values()),
        'three_seed_70_and_exact':sum(p['matched_for_intervention'] and p['three_seeds_70'] for p in returned.values()),'mean_before':mean(before),'mean_after':mean(means),
        'withheld_new_numeric_versions':{f'{a}/{b}':v for (a,b),v in withheld.items()},'stage':'complete' if final else 'checkpoint'}
    write(DATA/'validation.json',report);print(report)
if __name__=='__main__':
    import sys
    main('--final' in sys.argv)
