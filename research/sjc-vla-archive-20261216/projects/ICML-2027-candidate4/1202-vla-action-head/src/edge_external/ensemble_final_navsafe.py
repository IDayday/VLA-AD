"""Run final B on the fixed team PPU NavSafe population and verify single-proposal controls."""

from collections import Counter
import csv
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import bc_final_navsafe as bc
import gtrs_teacher_navsafe as native
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from interleave_campaigns import NAV_SRC
from navsafe_expert_comparison import EXPERT_NAMES, verify as verify_native
from navsafe_hard_reference import OLD_NAMES
from policy import HERE, RUNTIME
from promote_navsafe_balanced import task_file
from submit_campaign import BASELINE, DLC, submit


NAME='proposal-ensemble-se2-mean'
ROOT=RUNTIME/'navsafe'
HOME=ROOT/'ensemble-final-b'
LOCK=HOME/'actor.json'
READY=HOME/'B-eligible.json'
QUEUE=HOME/'shared-schedule.json'
SCRIPT=HERE/'ensemble_final_navsafe.sh'
REFERENCE=ROOT/'bc-final-b'
ORIGINAL=RUNTIME/'proposal-ensemble'
ENGINEERING=ROOT/'proposal-ensemble-engineering'
PRESET=ORIGINAL/'policies'/NAME/'hug-entry.json'
QUALIFIED=RUNTIME/'proposal-ensemble-exact-cpu/official/TEST/service-exact-complete.json'
HUG=TASK/'runtime/edge-evening/hugsim/corrected_heading_v1'/NAME/'full'
ADAPTER=('ensemble_final_navsafe.py','ensemble_final_navsafe_scene.py','ensemble_final_navsafe.sh','bc_final_navsafe.py',
         'gtrs_teacher_navsafe.py','local_c4_entry.py','actor_extension.py','proposal_ensemble_actor.py')
NATIVE_CASES=native.CASES
SINGLE='bc-mean-joint-a33'
BC_COMPLETE='c4-e4-navsafe-bc-final-b-matched-full-v1'


def registration():
    HOME.mkdir(exist_ok=True,parents=True)
    config=read(PRESET)
    exact=read(QUALIFIED)
    forecast=exact['exact_forecast']
    verify(TASK/forecast['path'],forecast['sha256'])
    announced=exact['original_policy']
    verify(TASK/announced['path'],announced['sha256'])
    if TASK/announced['path']!=PRESET or not exact['B_native_v2_qualified'] or exact['frames']!=12146:
        raise ValueError('The exact real deployed B predictor has no full NAVTEST authority')
    controls=read(HUG/'complete.json')
    verify(HUG/'protocol.json',controls['protocol_sha256'])
    actual=read(HUG/'protocol.json')
    if (actual['models']!={NAME:config} or controls['arm']!=NAME or controls['scenes']!=436 or controls['devices']!=16
            or controls['controller']!='corrected_heading_v1' or controls['scores']['hdscore']<.45):
        raise ValueError('The native HUG target must use the exact final B actor')
    actor,weights=(Path(config[k]) for k in ('plugin','weights'))
    for k,p in (('plugin',actor),('weights',weights)):
        verify(p,config[k+'_sha256'])
    program=read(weights)
    ensemble=TASK/program['freeze']
    verify(ensemble,program['freeze_sha256'])
    if ensemble!=ORIGINAL/'frozen-policy.json' or program['mode']!=NAME:
        raise ValueError('Changed declared six-head G2 policy')
    original_freeze=read(ROOT/'freeze.json')
    physical={k:v for k,v in original_freeze.items() if k!='frozen_weights'}
    if physical!={k:v for k,v in read(ENGINEERING/'freeze.json').items() if k!='frozen_weights'}:
        raise ValueError('Original engineering and formal team PPU case sources differ')
    baked=read(ENGINEERING/'real-feature-parity.json')
    input_proof=ENGINEERING/'dsw-v1/matched-input-dsw.json'
    verify(input_proof,baked['matched_causal_and_control_sha256'])
    if (not read(input_proof)['verified_after_handoff']
            or baked['matched_native_actor']!=digest(ENGINEERING/'actor.json')):
        raise ValueError('Missing original true DSW action/render/control linkage')
    boot=ENGINEERING/'dsw-v1/cache/rank-00/proposal-ensemble-live-first.npz'
    verify(boot,baked['first_raw_feature_dump_sha256'])
    import torch
    from proposal_ensemble_actor import load_policy

    torch.set_num_threads(1)
    predict=load_policy(weights)
    with np.load(boot,allow_pickle=False) as archived:
        value=predict(*(archived[k] for k in ('z','query','aux'))).numpy()
        difference=float(np.max(np.abs(value-archived[NAME])))
        if difference>1e-7:
            raise ValueError('The unchanged deployed HUG actor did not reproduce the original real DSW NavSafe command')
    proof=HOME/'exact-dsw-handoff-reuse.json'
    bc.store(proof,{'original_native_DSW':native.local.reference(input_proof),'real_registered_head':native.local.reference(actor),
        'real_registered_checkpoint':native.local.reference(weights),'actual_camera_features':native.local.reference(boot),
        'absolute_m_or_rad_max':difference,'torch_cpu_threads':1,'same_scene':baked['scene'],
        'real_LQR_native_evidence':native.local.reference(ENGINEERING/'real-feature-parity.json')})
    dependencies=(PRESET,QUALIFIED,HUG/'complete.json',HUG/'protocol.json',ensemble,TASK/forecast['path'],proof)
    document={'role':'final-ensemble-B','arm':NAME,'same_NAVTEST_forecast_sha256':forecast['sha256'],
              'official_navtest_scenes':exact['frames'],'v1':exact['native']['v1']['service_score'],
              'v2':exact['native']['v2']['service_score'],'HUG_corrected_native_scenes':controls['scenes'],
              'HUG_corrected_native_hdscore':controls['scores']['hdscore'],
              'phase':'Separate locked NavSafe evaluation after HUG and NAVSIM; all B weights and thresholds unchanged.',
              'registration_dependencies':{str(path):digest(path) for path in dependencies}}
    bc.store(READY,document)
    original=read(ENGINEERING/'actor.json')
    bc.store(LOCK,{'backbone_sha256':original['backbone_sha256'],
                   'arms':{NAME:{'plugin':native.local.reference(actor),'checkpoint':native.local.reference(weights),
                                 'dependencies':[native.local.reference(p) for p in (*dependencies,READY)]}},
                   'registration':'Exact single-frame CPU HUG/NAVSIM B reused in NavSafe PPU.'})
    bc.store(HOME/'freeze.json',{**original_freeze,'frozen_weights':native.identities()})
    schedule=read(REFERENCE/'schedule.json')
    shared=read(REFERENCE/'shared-schedule.json')
    if shared['original_schedule']!=digest(REFERENCE/'schedule.json'):
        raise ValueError('Unverified existing NavSafe shared dispatch order')
    bc.store(HOME/'schedule.json',{**schedule,'phase_freeze_sha256':digest(HOME/'freeze.json')})
    tokens=set(original_freeze['gate_tokens'])
    for row in shared['pairs'].values():
        if {t for t in row['order']}!={t for group in row['groups'].values() for t in group} or len(row['order'])!=132:
            raise ValueError('Both shared queues need exactly 132 original sealed case identities')
        if any(len(g)!=66 or tokens.intersection(g) for g in row['groups'].values()):
            raise ValueError('Overlapping or incomplete original length-balanced groups')
        tokens.update(row['order'])
    if len(tokens)!=280 or tokens!={r['token'] for r in original_freeze['rows']}:
        raise ValueError('Exact 16+264 named NavSafe population required')
    bc.store(QUEUE,{**shared,'original_schedule':digest(HOME/'schedule.json'),'primary_freeze':digest(HOME/'freeze.json'),
                   'shared_prior_original_order_sha256':digest(REFERENCE/'shared-schedule.json')})


def aggregate(scope, full_single=False):
    physics=read(ROOT/'freeze.json')
    gate=scope=='gate'
    roster={r['token']:r['source_recording'] for r in physics['rows'] if not gate or r['token'] in physics['gate_tokens']}
    expected={k:v for k,v in physics.items() if k!='frozen_weights'}
    series=[(HOME,NATIVE_CASES,(NAME,)),(ROOT,OLD_NAMES,BASELINE),(ROOT,EXPERT_NAMES,('expert',))]
    if gate or full_single:
        series.append((REFERENCE,NATIVE_CASES,(SINGLE,)))
    rows={t:{} for t in sorted(roster)}
    for root,groups,arms in series:
        if {k:v for k,v in read(root/'freeze.json').items() if k!='frozen_weights'}!=expected:
            raise ValueError(f'Mismatched physical NavSafe freeze {root}')
        x=verify_native(root,groups[:1] if gate else groups,arms)
        if x.keys()!=rows.keys():
            raise ValueError(f'Changed same-scene native membership {root}')
        for t,values in x.items():
            rows[t].update(values)
    for t,arms in rows.items():
        if any(a['observed']['first']!=arms[NAME]['observed']['first'] for a in arms.values()):
            raise ValueError(f'Physical first camera images and ego state changed at {t}')
    arm_names=tuple(next(iter(rows.values())))
    main=[]
    outcome={}
    for arm in arm_names:
        values=[s[arm] for s in rows.values()]
        native_scores=[x['score'] for x in values if x['state']=='SCORED']
        outcome[arm]={'DS':float(np.mean(native_scores)) if native_scores else None,'scored':len(native_scores),
                      'successes':sum(x['success'] for x in values),'termination':dict(Counter(x['reason'] for x in values))}
        if arm==NAME:
            main=native_scores
    pairs={}
    for arm in arm_names[1:]:
        keys=[t for t in rows if rows[t][NAME]['state']==rows[t][arm]['state']=='SCORED']
        delta=np.asarray([rows[t][NAME]['score']-rows[t][arm]['score'] for t in keys])
        info={'mean_delta':float(delta.mean()) if len(delta) else None,'scored':len(keys),
              'wins_losses_ties':[int((delta>0).sum()),int((delta<0).sum()),int((delta==0).sum())]}
        if not gate and len(keys):
            groups,inv=np.unique([roster[t] for t in keys],return_inverse=True)
            gen=np.random.default_rng(271011)
            w=gen.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
            samples=w@np.bincount(inv,weights=delta)/(w@np.bincount(inv))
            info.update(ci95_source_recordings=np.quantile(samples,[.025,.975]).tolist(),source_recordings=len(groups))
        pairs[arm]=info
    destination=HOME/('matched-full-with-single' if full_single else f'matched-{scope}')
    destination.mkdir(exist_ok=True)
    path=destination/'paired-scenes.csv'
    with path.with_suffix('.pending').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('case','source_recording',*arm_names))
        writer.writerows([t,roster[t],*(x[arm]['score'] for arm in arm_names)] for t,x in rows.items())
    path.with_suffix('.pending').replace(path)
    write(destination/'complete.json',{'scope':scope,'main':NAME,'scenes':len(rows),'scored':len(main),
              'DS':outcome[NAME]['DS'],'all_arms':outcome,'pairwise':pairs,
              'v2_eligible':digest(READY),'phase_freeze':digest(HOME/'freeze.json'),
              'original_source_camera_and_state_on_each_pair':True,'csv':digest(path)})
    print(destination, len(rows), outcome, pairs, flush=True)


def submit_all():
    registration()
    owned=('ensemble_final_navsafe.py','ensemble_final_navsafe_scene.py','ensemble_final_navsafe.sh',
           'bc_final_navsafe.py','gtrs_teacher_navsafe.py','proposal_ensemble_actor.py',
           'navsafe_expert_comparison.py','navsafe_hard_reference.py','actor_extension.py','local_c4_entry.py')
    files=[HERE/name for name in dict.fromkeys((*NAV_SRC,*owned))]
    required=[HOME/name for name in ('B-eligible.json','actor.json','freeze.json','schedule.json','shared-schedule.json',
                                     'exact-dsw-handoff-reuse.json')]
    ids={}
    def register(key, args, deps=(), gpu=0, extra=()):
        task='c4-e4-navsafe-ensemble-final-b-'+key
        if not task_file(task).is_file():
            submit(task,['{python}','-B','src/edge_external/ensemble_final_navsafe.py',*args],files,
                   gpus=gpu,priority=-24 if gpu else -23,deps=deps,gates=[*required,*extra],job=DLC)
        ids[task]=digest(task_file(task))
        return task
    first=register('gate-v1',['gate-native'],gpu=16)
    gate=HOME/'matched-gate/complete.json'
    pools=[register(f'pooled-{i:02}-{i+1:02}-v1',['balanced',NATIVE_CASES[i+1],'--shard',str(i)],
                    deps=(first,),gpu=16,extra=(gate,)) for i in (0,2)]
    primary=register('matched-full-v1',['aggregate','full'],deps=pools)
    register('matched-full-bc-control-v1',['aggregate','paired'],deps=(primary,BC_COMPLETE))
    write(HOME/'queue.json',{'arm':NAME,'actual_node':DLC,'scenes':280,'execution':'same 16 real PPU, shared 132 twice, one scene per card',
         'source_case_roster_and_pool':digest(QUEUE),'registered_utc':utc(),'tasks':ids,
         'eligible':str(READY),'native_gate':str(gate),'native_result':str(HOME/'matched-full/complete.json'),
         'controlled_same_scenario':str(HOME/'matched-full-with-single/complete.json')})


if __name__=='__main__':
    op,*args=sys.argv[1:]
    with (patch.multiple(native,ARM=NAME,ARMS=(NAME,),NAV=HOME,NATIVE=HOME,LOCK=LOCK,ADAPTER=ADAPTER),
          patch.multiple(bc,NAME=NAME,HOME=HOME,LOCK=LOCK,READY=READY,QUEUE=QUEUE,SCRIPT=SCRIPT,SECOND_DLC=DLC,
                         digest=lambda x:digest(Path(x)))):
        if op=='register':
            submit_all()
        elif op=='gate-native':
            bc.launch(['gate',NATIVE_CASES[0],'--arms',NAME])
            aggregate('gate')
        elif op=='actor':
            with patch.multiple(native.local,LOCK=LOCK,ARMS=(NAME,)):
                native.local.actor('navsafe',args)
        elif op=='aggregate':
            aggregate('full',args[0]=='paired')
        else:
            bc.launch([op,*args])
