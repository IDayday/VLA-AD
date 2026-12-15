"""Compare commands, motion and termination for the ePDMS B and the two joint controls."""
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'src/edge_evening'))
from hug_control_audit import episode

ROOT=TASK/'runtime/edge-target-explore'
OUT=TASK/'results/evening-scorecard/closed-deployment'


def read(path):
    return json.loads(path.read_bytes())


def checked(record):
    path=TASK/record['path']
    with path.open('rb') as f:
        assert file_digest(f,'sha256').hexdigest()==record['sha256']
    return path


def get(folder):
    data=episode(folder)
    summary=data['summary'].copy()
    initial=data['plans'][0,:,:2]
    distances=np.linalg.norm(np.diff(data['box'][:,:2],axis=0),axis=1)
    summary.update({'initial_plan_arc_m':float(np.linalg.norm(np.diff(initial,axis=0,prepend=[[0.,0.]]),axis=1).sum()),
                    'initial_plan_first_waypoint_m':float(np.linalg.norm(initial[0])),
                    'initial_applied_acc':float(data['controls'][0,0]),'initial_abs_steer_rate':float(abs(data['controls'][0,1])),
                    'observed_distance_m':float(distances.sum()),'first_four_observed_intervals_m':float(distances[:4].sum()),
                    'ended_before_five_boxes':float(len(data['box'])<5)})
    return data['identity'][0],(data['identity'],summary,data['native'],data['trace'])


def main():
    new=read(ROOT/'human-v2-reactive-transfer/HUG-hard-accepted.json')
    old=read(ROOT/'six-hard-closure/same-hardware/four-runs.json')
    specs={'v2_hard':new['verified_fmt_hdg']['official'],
           'joint_hard':old['complete_native_executions']['hard_other_node'],
           'joint_one_third':old['complete_native_executions']['B_original']}
    actual_cards=new['verified_fmt_hdg']['ordered_16_devices']
    assert actual_cards==[c['uuid'] for c in old['native_physical_card_layout']['hard_other_node']]
    assert set(actual_cards).isdisjoint({c['uuid'] for c in old['native_physical_card_layout']['B_original']})
    arms={}
    for key,spec in specs.items():
        p=checked(spec);d=read(p)
        assert (d['scenes'],d['reconstructions'],d['controller'])==(436,81,'corrected_heading_v1')
        root=p.parent/'episodes'/d['arm']
        with ThreadPoolExecutor(max_workers=6) as pool:
            arms[key]=dict(pool.map(get,sorted(f.parent for f in root.glob('*/*/accepted.json'))))
        assert len(arms[key])==436
    ids=sorted(arms['v2_hard'])
    for arm,rows in arms.items():
        assert set(rows)==set(ids)
        assert all(rows[t][0]==arms['v2_hard'][t][0] for t in ids)
    groups,idx,counts=np.unique([arms['v2_hard'][t][0][2] for t in ids],return_inverse=True,return_counts=True)
    assert len(groups)==81
    draws=np.random.default_rng(271160).multinomial(81,np.full(81,1/81),size=10000)
    def paired(x):
        boots=(draws@np.bincount(idx,weights=x))/(draws@counts)
        return {'delta':float(x.mean()),'ci95':np.quantile(boots,[.025,.975]).tolist()}
    def metric(arm,name):
        return np.array([arms[arm][t][1][name] for t in ids],float)
    fields=('hdscore','rc','pdms','nc','ttc','completed_90p','terminal_collision','stopped_steps','backward_ego_steps',
            'rearward_command_steps','terminal_speed_mps','decision_count','initial_plan_arc_m','initial_plan_first_waypoint_m',
            'initial_applied_acc','initial_abs_steer_rate','observed_distance_m','first_four_observed_intervals_m','ended_before_five_boxes')
    means={k:{q:float(metric(k,q).mean()) for q in fields} for k in arms}
    effects={}
    for left,right in [('v2_hard','joint_one_third'),('v2_hard','joint_hard'),('joint_one_third','joint_hard')]:
        e={k:paired(metric(left,k)-metric(right,k)) for k in fields}
        left_col,right_col=metric(left,'terminal_collision'),metric(right,'terminal_collision')
        event={}
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            mask=(left_col==a)&(right_col==b)
            event[f'candidate_collision_{a}_reference_collision_{b}']={'scenes':int(mask.sum()),
                'contribution_to_total_HD_difference':paired(mask*(metric(left,'hdscore')-metric(right,'hdscore'))),
                'contribution_to_total_RC_difference':paired(mask*(metric(left,'rc')-metric(right,'rc')))}
        assert sum(x['scenes'] for x in event.values())==436
        assert abs(sum(x['contribution_to_total_HD_difference']['delta'] for x in event.values())-e['hdscore']['delta'])<1e-10
        e['terminal_event_counts_and_additive_posthoc_contributions']=event
        effects[left+' minus '+right]=e
    file=OUT/'hug-epdms-matched-motion.csv'
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=('scene','reconstruction','arm','native_sha256','trace_sha256',*fields));writer.writeheader()
        for t in ids:
            for arm,observed in arms.items():
                ident,values,native,trace=observed[t]
                writer.writerow({'scene':t,'reconstruction':ident[2],'arm':arm,'native_sha256':native,'trace_sha256':trace,**{k:values[k] for k in fields}})
    with file.open('rb') as f:checksum=file_digest(f,'sha256').hexdigest()
    doc={'scenes':436,'reconstructions':81,'contrast_population':'Same initial cameras, scenario seed, ego state and corrected-heading protocol. Rollouts then evolve independently.',
         'same_ranked_physical_devices':['v2_hard','joint_hard'],'other_physical_node':['joint_one_third'],'actual_sources':specs,
         'distance_definition':'Sum of position increments between the first and last recorded post-control boxes. First four increments cover one second, carrying terminal positions forward if needed.',
         'bootstrap_draws':10000,'seed':271160,'native_episode_rows_sha256':checksum,'means':means,'effects':effects}
    (OUT/'hug-epdms-matched-motion.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    for pair,e in effects.items():
        print(pair,[(k,round(e[k]['delta'],4),np.round(e[k]['ci95'],4).tolist()) for k in ('hdscore','rc','stopped_steps','initial_plan_arc_m','observed_distance_m','completed_90p','terminal_collision')])

if __name__=='__main__':
    main()
