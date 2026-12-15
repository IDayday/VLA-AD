"""Pair the frozen matched DrivoR teacher control with the original GTRS and native expert."""

import argparse

import numpy as np

from gtrs_drivor_a20_actor import NAME
from gtrs_drivor_a20_eval import ADAPTER, LOCK, NAV, NATIVE, PLAN
from gtrs_teacher_source import TASK, digest, read, utc, write
from interleave_campaigns import NAV_SRC
from navsafe_expert_comparison import EXPERT_NAMES, ROOT, verify
from policy import HERE
from promote_navsafe_balanced import task_file
from source_clearance_screen import recording_bootstrap
from submit_campaign import DLC, SECOND_DLC, submit
from ungated_results import NAV_CASES

GTRS = ROOT/'gtrs-final-eligible'
GTRS_ARM = 'gtrs-joint-a20'
FIRST= 'c4-e4-navsafe-gtrs-final-eligible-balanced-00-v1'
SOURCE_GATE= 'c4-e4-navsafe-gtrs-final-eligible-matched-gate-v1'
SOURCE_FULL= 'c4-e4-navsafe-gtrs-final-eligible-matched-full-v1'
PREFIX='c4-e4-navsafe-drivor-gtrs-a20-'
FIRST_CHECK=NAV/'gtrs-first-66-for-compute.json'


def frozen_for_first_66():
    groups=read(GTRS/'schedule.json')['layouts']['4']['shards']
    group=set(groups[0])
    original=verify(GTRS,[NAV_CASES[1]],(GTRS_ARM,))
    expert=verify(ROOT,[EXPERT_NAMES[1]],('expert',))
    if original.keys()!=group or expert.keys()!=group or len(group)!=66:
        raise ValueError('Prospective control computation must use the complete first originally planned GTRS 66')
    if any(original[t][GTRS_ARM]['observed']['first']!=expert[t]['expert']['observed']['first'] for t in group):
        raise ValueError('The partial matched original GTRS and expert physical origin changed')
    native=[(original[t][GTRS_ARM]['score'],expert[t]['expert']['score']) for t in sorted(group)]
    complete=[(a,b) for a,b in native if a is not None and b is not None]
    if len(complete)!=66:
        raise ValueError('First GTRS production prioritization requires all 66 same-scene native scores')
    a,b=np.asarray(complete).T
    ds,delta=float(a.mean()),float((a-b).mean())
    text={'matched_real_scenes':66,'development_scene_set':False,'gtrs':ds,
          'expert':float(b.mean()),'gtrs_minus_expert':delta,'threshold_70_or_delta_3':ds>=70. or delta>=3.,
          'original_group_sha256':digest(GTRS/NAV_CASES[1]/'accepted.json'),
          'native_reference_group_sha256':digest(ROOT/EXPERT_NAMES[1]/'accepted.json'),'timestamp':utc()}
    write(FIRST_CHECK,text)
    print(text,flush=True)


def report(scope):
    count=1 if scope=='gate' else 5
    arms=((NAV,NAV_CASES[:count],NAME),(GTRS,NAV_CASES[:count],GTRS_ARM),(ROOT,EXPERT_NAMES[:count],'expert'))
    results={}
    source=read(GTRS/'freeze.json')
    for here,batches,name in arms:
        if {key:value for key,value in read(here/'freeze.json').items() if key!='frozen_weights'} != {
                key:value for key,value in source.items() if key!='frozen_weights'}:
            raise ValueError('Native expert or matched teacher diverges from the exact camera and LQR scene/route/simulation contract')
        results[name]=verify(here,batches,(name,))
    paired=sorted(results[GTRS_ARM])
    if len(paired)!=(16 if scope=='gate' else 280) or any(set(c)!=set(paired) for c in results.values()):
        raise ValueError('Need the identical original population fully consumed by all three arms')
    truth={r['token']:r['source_recording'] for r in source['rows']}
    for token in paired:
        if len({str(results[k][token][k]['observed']['first']) for _,_,k in arms})!=1:
            raise ValueError('Native actor first observation mismatch')
    comparisons={}
    gtrs=np.array([results[GTRS_ARM][t][GTRS_ARM]['score'] for t in paired],dtype=float)
    for baseline in (NAME,'expert'):
        other=np.array([results[baseline][t][baseline]['score'] for t in paired],dtype=float)
        keep=np.isfinite(other)&np.isfinite(gtrs)
        dif=gtrs[keep]-other[keep]
        # Fixed 16 is an engineering set; the same paired bootstrap is descriptive there.
        comparisons[baseline]={'matched':int(keep.sum()),'gtrs':float(gtrs[keep].mean()),'control':float(other[keep].mean()),
                                'gtrs_minus_control':float(dif.mean()), **recording_bootstrap(dif,np.array([truth[t] for t in paired])[keep]),
                                'win_loss_tie': [int((dif>0).sum()),int((dif<0).sum()),int((dif==0).sum())]}
    out=NAV/('aligned-'+scope)
    out.mkdir(exist_ok=True)
    write(out/'complete.json',{'scope':scope,'real_scenes':len(paired),'rows':paired,'same_readout':read(PLAN)['rule'],
          'student_training':read(PLAN)['fixed_training'],'comparisons':comparisons,'frozen_baseline':digest(LOCK),'timestamp':utc()})


def stage(job,scope):
    if scope=='full':
        if not FIRST_CHECK.is_file():
            frozen_for_first_66()
        if not read(FIRST_CHECK)['threshold_70_or_delta_3']:
            raise ValueError('First original native 66 did not attain DS70 or +3 expert points')
    entry=NAV/'dsw-v1/matched-input-dsw.json'
    if read(entry)['actor']!=digest(LOCK) or not (NATIVE/'matched-teachers.json').is_file():
        raise ValueError('Need two native NAVSIM and real PPU paths for the same matched policy')
    sources=[HERE/name for name in dict.fromkeys((*NAV_SRC,*ADAPTER,'gtrs_drivor_a20_navsafe_plan.py',
                   'navsafe_expert_comparison.py','source_clearance_screen.py','ungated_results.py'))]
    req=(entry,NAV/'freeze.json',NAV/'schedule.json',LOCK,PLAN,NATIVE/'matched-teachers.json')
    native=['{python}','-B','src/edge_external/gtrs_drivor_a20_eval.py']
    auditor=['{python}','-B','src/edge_external/gtrs_drivor_a20_navsafe_plan.py']
    gate=PREFIX+'same-gate-v1'
    verify_gate=PREFIX+'same-gate-verify-v1'
    def registered(name,cmd,deps,gpus,required=req):
        if not task_file(name).is_file():
            submit(name,cmd,sources,gpus=gpus,priority=-11 if gpus else -21,job=job,deps=deps,gates=required)
    registered(gate,[*native,'gate',NAV_CASES[0],'--arms',NAME],[FIRST,SOURCE_GATE],16)
    registered(verify_gate,[*auditor,'report','gate'],[gate],0)
    if scope=='full':
        ids=[]
        for i,name in enumerate(NAV_CASES[1:]):
            task=PREFIX+f'balanced-{i:02}-v1'
            registered(task,[*native,'balanced',name,'--shard',i],[verify_gate],16,[*req,FIRST_CHECK])
            ids.append(task)
        registered(PREFIX+'aligned-full-v1',[*auditor,'report','full'],[*ids,SOURCE_FULL],0)
    write(NAV/'native-queue-registration.json',{'requested_scope':scope,'binding':job,'gate':gate,'verified_gate':verify_gate,
           'full_registration_conditions_path':str(FIRST_CHECK),'project_major_priority_untouched':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('screen','stage','report'))
    parser.add_argument('scope',nargs='?',choices=('gate','full'))
    parser.add_argument('--job',choices=(DLC, SECOND_DLC))
    a=parser.parse_args()
    if a.stage=='screen':
        frozen_for_first_66()
    elif a.stage=='stage':
        stage(a.job,a.scope)
    else:
        report(a.scope)
