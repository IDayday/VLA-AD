"""Compare actor positions over matched zero/recovery world rollouts."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def load(item):
    obs=json.loads(Path(item['entry']['observation']).read_text());w=json.loads(Path(obs['world_source']).read_text());return obs,w['branches']['route_follow']['world']


def main():
    j=json.loads((ROOT/'operations/g_first_pilot_round1_prepared_20261125/COHORT_AND_SELECTION.json').read_text());zero={(x['parent_session'],x['source_train_token']):x for x in j['all_qualified_states'] if x['requested_offset_m']==0};rows=[];excluded=[]
    for entry in j['qualified_recovery_pool']:
        key=(entry['parent_session'],entry['source_train_token'])
        if key not in zero:excluded.append(entry['entry']['key']);continue
        a,aw=load(zero[key]);b,bw=load(entry);assert len(aw)==len(bw);take=b['takeover_step'];assert take==a['takeover_step']
        actors={};different_presence=0
        for n,(sa,sb) in enumerate(zip(aw,bw)):
            assert sa['step']==sb['step'] and sa['timestamp_us']==sb['timestamp_us']
            da={x['track_token']:x for x in sa['actors']};db={x['track_token']:x for x in sb['actors']};different_presence+=len(set(da)^set(db))
            for tok in set(da)&set(db):
                x,y=da[tok],db[tok];assert x['kind']==y['kind']
                distance=float(np.linalg.norm(np.asarray(x['center_xy_heading'][:2])-np.asarray(y['center_xy_heading'][:2])))
                info=actors.setdefault(tok,dict(kind=x['kind'],source_zero=x['source'],source_shift=y['source'],max_before_inclusive_m=0.,max_future_m=0.,max_before_step=None,max_future_step=None))
                field='max_before_inclusive_m' if n<=take else 'max_future_m';loc='max_before_step' if n<=take else 'max_future_step'
                if distance>info[field]:info[field]=distance;info[loc]=n
        rows.append(dict(key=entry['entry']['key'],source_train_token=entry['source_train_token'],takeover_step=take,world_steps=len(aw),presence_differences_across_steps=different_presence,actors=actors))
    out=dict(status='completed_descriptive_audit',scope='Matched prior optimization TRAIN worlds; actor position differences only, no claim of causal interaction, visual correctness or trained model effect. Future actor states are diagnostic labels, not model input.',threshold_m=.1,matched_pairs=len(rows),excluded_no_zero=excluded,records=rows)
    p=ROOT/'operations/navhard_baseline_selection_20261125/WORLDENGINE_ACTOR_RESPONSE_AUDIT.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(pairs=len(rows),reactive_actor_pairs=sum(any(v['source_shift']=='reactive_IDM' for v in x['actors'].values()) for x in rows),pairs_with_reactive_pre_change=sum(any(v['source_shift']=='reactive_IDM' and v['max_before_inclusive_m']>.1 for v in x['actors'].values()) for x in rows),pairs_with_reactive_future_change=sum(any(v['source_shift']=='reactive_IDM' and v['max_future_m']>.1 for v in x['actors'].values()) for x in rows),excluded=len(excluded))))


if __name__=='__main__':main()
