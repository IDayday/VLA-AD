"""Verify the promised population, 3-seed gates and selected replay positions."""
import csv,gzip
from decimal import Decimal
from collections import Counter
from base import *
from criteria import evaluate

def endpoint(rec):
    n=rec['last_valid_token_index']; suffix=rec['turn_ending_token_ids']
    assert len(suffix)==2 and rec['closed_assistant_token_ids'][-len(suffix):]==suffix and n+1==rec['cache_length']
    return {'last_content_token':n-len(suffix),'assistant_end':n-len(suffix)+1,'end_newline':n}

def turn_trace(rec):
    return {k:rec[k] for k in ('assistant_text','reasoning','closed_assistant_token_ids','turn_ending_token_ids','mrope_anchor')}

def main():
    from common import FORMAL
    totals=Counter()
    for seed in SEEDS:
        source=FORMAL/f'nav-score/v1-train/v1-TRAIN/summary/rl-{seed}.csv.gz'
        with gzip.open(source,'rt') as f:
            seen=set()
            for r in csv.DictReader(f):
                assert r['token'] not in seen and int(r['seed'])==seed and r['model']=='rl'
                totals[r['token']]+=Decimal(r['score']);seen.add(r['token'])
            assert len(seen)==85813
    expected={t for t,v in totals.items() if v<Decimal('2.10')}
    pop=read(WORK3/'population.json')
    assert expected==set(pop['tokens']) and len(expected)==722
    report=read(WORK3/'acceptance.json')
    assert report['status']=='accepted' and {r['token'] for r in report['rows']}==expected
    assert sum(x['old'] for x in report['rows'])==232
    verified_original=0
    for directory in (WORK3/'smoke').glob('*/original'):
        c=case(directory.parent.name)
        runs=read(directory/'inference.json')['runs']; scored=read(directory/'scoring.json')
        for seed in SEEDS:
            k=str(seed); base=original(c,seed); obs=runs[k]
            assert all(obs[f]==base[f] for f in ('assistant_text','generated_token_ids','closed_assistant_token_ids',
                       'turn_ending_token_ids','expert_noise_sha256','processed_input_sha256','native_trajectory',
                       'submitted_trajectory','mrope_anchor'))
            assert scored[k]['metrics']==c['scores'][k]
            verified_original+=1
    assert verified_original==9
    all_trials=0
    for row in report['rows']:
        t=row['token']; c=case(t)
        material=read(WORK3/'evidence'/t/'ready.json')['trajectories']
        assert all(material[str(s)]['metrics']==c['scores'][str(s)] for s in SEEDS)
        trials=list((WORK3/'jobs'/t).glob('*/request.json'))
        assert len(trials)==row['new_attempts'] and len(trials)<=9
        for request in trials:
            score=read(request.with_name('scoring.json'))
            decision=read(request.with_name('decision.json'))
            gate=evaluate({k:s['metrics'] for k,s in score.items()},c['scores'])
            assert all(decision[k]==v for k,v in gate.items())
            assert not request.with_name('error.json').exists()
        if row['label'] in ('A1','A2'):
            assert trials
            if not row['accepted']:
                stop=read(Path(row['evidence']))['stop_reason']
                assert stop and all(word not in stop for word in ('待完成验收','待回执','待评分')),t
        all_trials+=len(trials)
    assert all_trials==report['counts']['new_scored'] and not list((WORK3/'incoming').glob('*.json'))
    pairs=read(WORK3/'accepted-pairs.json')
    replay={}
    for t,p in pairs.items():
        row=p['chosen']; case_data=case(t); d=Path(row['path'])
        positions={};scores={}; hashes={}
        for seed in SEEDS:
            k=str(seed); base=original(case_data,seed)
            if row['format']=='v1':
                obs=read(d/f'{seed}.inference.json');metrics=read(d/f'{seed}.score.json')['metrics']
            else:
                obs=read(d/'inference.json')['runs'][k]
                metrics=(read(d/'scoring.json')[k]['metrics'] if row['format']=='v3' else read(d/'score.json')['runs'][k]['metrics'])
            assert all(base[f]==obs[f] for f in ('processed_input_sha256','expert_noise_sha256','turn_ending_token_ids'))
            assert obs['reasoning']==row['style']['corrected'] and obs['action_seed']==seed and obs['submitted_trajectory']==obs['native_trajectory'][4:40:5]
            assert obs['assistant_text'].endswith(obs['reasoning'])
            assert base['assistant_text'][:-len(base['reasoning'])]==obs['assistant_text'][:-len(obs['reasoning'])]
            scores[k]=metrics
            positions[k]={'original':endpoint(base),'corrected':endpoint(obs)}
            hashes[k]={'input':obs['processed_input_sha256'],'noise':obs['expert_noise_sha256']}
            if seed==SEEDS[0]:
                turns={'original':turn_trace(base),'corrected':turn_trace(obs)}
            else:
                assert turns=={'original':turn_trace(base),'corrected':turn_trace(obs)}
        gate=evaluate(scores,case_data['scores'])
        assert gate['accepted'] and abs(gate['mean']-row['mean'])<1e-12
        replay[t]={'positions':positions,'baseline':p['baseline'],'corrected_path':str(d),'format':row['format'],
                   'baseline_scores':case_data['scores'],'corrected_scores':scores,'mean':gate['mean'],
                   'length_and_anchor_matched':p['matched_for_intervention'],'turns':turns,
                   'per_seed_sha256':hashes,'three_seeds_70':p['three_seeds_70']}
    write(WORK3/'replay-index.json',replay)
    write(WORK3/'validation.json',{'status':'verified','exact_decimal_population':len(expected),'verified_replay_pairs':len(replay),
          'forced_original_seed_replays':verified_original,'baseline_metric_replays':len(expected)*3,
          'verified_new_three_seed_candidate_decisions':all_trials,'new_candidate_seed_scores':all_trials*3,
          'same_length_sentence_and_anchor':sum(x['length_and_anchor_matched'] for x in replay.values())})
    print('Verified population, source inputs, per-seed gate and all replay endpoints.',len(replay))
if __name__=='__main__':main()
