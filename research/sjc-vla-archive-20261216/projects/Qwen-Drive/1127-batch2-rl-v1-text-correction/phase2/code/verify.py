"""Independently validate pair membership, 0–4 s coverage, and action gates."""
from collections import Counter
from pathlib import Path
import numpy as np
from paths import *
from pipeline import assess

def main():
    d=read(RUN/'summary.json')
    expected=set(TOKENS)
    assert {r['token'] for r in d['details']}==expected
    for token in expected:
        directory=RUN/'jobs'/token; case=case_for(token)
        for p in directory.glob('*/request.json'):
            row=read(p); preds=read(p.with_name('inference.json')); receipt=read(p.with_name('score.json'))
            assert row['token']==token and set(receipt['runs'])==set(map(str,SEEDS))
            flags=[]
            for s in SEEDS:
                k=str(s); obs=receipt['runs'][k]; pred=preds['runs'][k]; base=original(case,s)
                assert all(pred[f]==base[f] for f in ('expert_noise_sha256','processed_input_sha256'))
                assert pred['assistant_text']==(row['text'] or base['assistant_text'])
                if not row['text']: assert np.array_equal(pred['native_trajectory'],base['native_trajectory'])
                assert np.array_equal(pred['native_trajectory'][4:40:5], pred['submitted_trajectory'])
                assert len(pred['native_trajectory'])==50 and len(obs['simulated_poses'])==41 and obs['interval_s']==0.1
                assert np.isclose(obs['feedback']['arc_m'][-1],np.linalg.norm(np.diff(np.array(obs['simulated_poses'])[:,:2],axis=0),axis=1).sum())
                assert (obs['feedback']['offroad_frames']==0)==(obs['metrics']['drivable_area_compliance']==1)
                gate=assess(case['scores'][k],obs['metrics']); assert obs['pass']==gate['pass']
                flags.append(gate)
            accepted=flags[1]['pass'] and (flags[0]['pass'] or flags[2]['pass']) and all(v['safe'] for v in flags)
            assert receipt['accepted']==accepted
        for tag in ('original','paraphrase','target'):assert (directory/tag/'score.json').is_file()
    for t in TOKENS[:4]:
        p=read(RUN/'probe'/f'{t}.json')
        assert set(p['sites'])=={'identity',*(f'L{l}_{k}' for l in (16,24) for k in ('content_end','im_end','newline'))}
        assert all(r['metrics']['score']==0 for r in p['sites']['identity']['runs'].values())
        assert all(p['sites'][site]['residual_delta_norm']>0 for site in p['sites'] if site!='identity')
    arms=read(RUN/'selection.json')['tokens']
    for arm in ('free','guided'):
        for t in arms:
            pairs=[read(RUN/'jobs'/t/f'{arm}{n}'/'request.json') for n in (1,2)]
            assert pairs[0]['text']!=pairs[1]['text']
            assert pairs[0]['proposal']['parent']=='original' and pairs[1]['proposal']['parent'] in ('original',f'{arm}1')
    print("Exact source IDs, noise, 0–4 s arrays, score population, paired gates, arm budgets and all probe cells verified.")
if __name__=='__main__':main()
