"""Freeze and run both eligible continuation arms once in an independent 436 pair."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import anchor_hug
import bc_continuation_hug as panel
from anchor_explore import TASK, digest, read, unchanged
from bc_expand import bind
from hug_panel import CONTROLLER
from hug_panel_replication import paired
from hug_search import NODE, RUNTIME, episode


ROOT=panel.ROOT/'paired-full'
PLAN=TASK/'research/edge-bc-teacher-continuation-hug-full.md'
PANEL_DONE=panel.GROUP+'-pair-gate-compare'
GROUP='c4-e4-bc-continuation-hug-paired-full'
AUDIT=TASK/'runtime/edge-target-explore/hug32-selection-error/accepted.json'
PROGRAM=Path(__file__)
ARMS=list(panel.ARMS)
COMPS=(panel.BC,'expert')


def register():
    receipt=ROOT/'frozen.json'
    if receipt.exists():
        return read(receipt)
    panel_roster=anchor_hug.roster()
    roster=Path(anchor_hug.hug.simulator_run.POPULATION)
    parsed=read(roster)
    if (len(parsed),len({x['reconstruction'] for x in parsed}),len(panel_roster))!=(436,81,32):
        raise ValueError('Require the exact corrected-heading 436 test and original 32')
    eligible=read(panel.ROOT/'admitted.json')
    if set(eligible['eligible_exact_B'])!=set(ARMS) or not PLAN.is_file() or not AUDIT.is_file():
        raise ValueError('Independent 436 scope requires the two independent valid NAVSIM B identities')
    models={}
    for name in ARMS:
        if (RUNTIME/name/'gate/complete.json').exists() or (RUNTIME/name/'full/complete.json').exists():
            raise ValueError('Preregistration must precede the new 32 and full performance receipts')
        _,model=panel.model(name)
        native=panel.ROOT/'hug-proofs'/(name+'.json')
        verified=read(native)
        if eligible['eligible_exact_B'][name]!=bind(native) or verified['official']['v2']['score']<92:
            raise ValueError('Frozen model requires its actual native v2 identity and B qualification')
        models[name]={'model':bind(model),'verified_fit':bind(native),'real_DSW':bind(RUNTIME/name/'smoke/complete.json'),
                      'gate_native_at_registration':False,'full_native_at_registration':False}
    result={'signed_before_new_32_utc':datetime.now(timezone.utc).isoformat(),'plan':bind(PLAN),'code':bind(PROGRAM),
            'audit':bind(AUDIT),'same_panel':bind(panel.ROOT/'admitted.json'),'arms':models,'controller':CONTROLLER,
            'full_roster':{'path':str(roster),'sha256':digest(roster)},'both_full_regardless_of_panel_results':True,
            'existing_canonical_full_ids':{name:full_id(name) for name in ARMS},
            'comparators':{n:bind(RUNTIME/n/'full/complete.json') for n in COMPS},'same_reference_direct_start_hd':.45}
    unchanged(receipt,result)
    return result


def full_id(name):
    return panel.GROUP+'-full-'+panel.ARMS[name]


def launch(name):
    signed=register()
    if signed['code']!=bind(PROGRAM) or signed['plan']!=bind(PLAN):
        raise ValueError('The independent 436 preregistration changed')
    dest=RUNTIME/name/'full'
    identity=signed['arms'][name]
    _,model=panel.model(name)
    if identity['model']!=bind(model) or identity['real_DSW']!=bind(RUNTIME/name/'smoke/complete.json'):
        raise ValueError('Incorrect native interface for the identical eligible B actor')
    final=dest/'complete.json'
    if final.exists():
        accepted=read(final)
        spec=read(dest/'protocol.json')
        if ((accepted['controller'],accepted['scenes'],accepted['reconstructions'])!=(CONTROLLER,436,81)
                or accepted['protocol_sha256']!=digest(dest/'protocol.json')
                or spec['models'][name]['weights_sha256']!=digest(model)):
            raise ValueError('Existing native full comparison belongs to a different actor')
        return
    authority=ROOT/(name+'-authority.json')
    unchanged(authority,{'full_nomination':name,'independent_pair':bind(ROOT/'frozen.json'),'original_panel_is_not_an_admission_gate':True})
    with (patch.object(anchor_hug,'ROOT',panel.ROOT),patch.object(anchor_hug,'model',panel.model),
          patch.object(anchor_hug,'ACTOR',panel.ACTOR),patch.object(anchor_hug,'SELECTION',authority)):
        anchor_hug.launch(name,'full')


def schedule():
    register()
    wait=[]
    for name in ARMS:
        id_=full_id(name)
        if (RUNTIME/name/'full/complete.json').is_file():
            continue
        wait.append(id_)
        existing=TASK/'records/edge-cluster/tasks'/(id_+'.json')
        if existing.exists():
            raise ValueError('The predeclared canonical one-run full id has already been signed elsewhere')
        command(id_,name,[PANEL_DONE])
    command(GROUP+'-compare',None,wait)


def command(id_,name,after):
    args=[sys.executable,'-B','src/edge_cluster/submit.py',id_,'--group',GROUP,
          '--gpus','16' if name else '0','--cpus','80' if name else '8','--mem-gb','345' if name else '24',
          '--priority','-14' if name else '-31']
    if name:
        args+=['--job',NODE]
    for p in (PROGRAM,Path(panel.__file__),panel.ACTOR,PLAN,Path(anchor_hug.__file__),TASK/'src/edge_hugsim/actor.py'):
        args+=['--code',str(p.relative_to(TASK))]
    for key in after:
        args+=['--after',key]
    prerequisites=[ROOT/'frozen.json']
    if name:
        prerequisites.append(RUNTIME/name/'smoke/complete.json')
    else:
        prerequisites.extend(RUNTIME/n/'full/complete.json' for n in (*ARMS,*COMPS))
    for p in prerequisites:
        args+=['--require-input',str(p.relative_to(TASK))]
    subprocess.run([*args,'--','{python}','-Bu',str(PROGRAM.relative_to(TASK)),'full' if name else 'compare',
                    *(['--name',name] if name else [])],cwd=TASK,check=True,stdout=subprocess.DEVNULL)
    print(id_,flush=True)


def collect(name,stage,tokens):
    d=RUNTIME/name/stage
    p=d/'complete.json'
    s=read(p)
    proto=d/'protocol.json'
    if ((s['controller'],s['scenes'],s['reconstructions'])!=(CONTROLLER,436 if stage=='full' else 32,81 if stage=='full' else 32)
            or s['protocol_sha256']!=digest(proto)):
        raise ValueError('An independent source continuation run is not accepted or lacks native coverage')
    return dict(episode(d/'episodes'/name/t/'accepted.json') for t in tokens),bind(p)


def compare():
    authority=register()
    path=Path(authority['full_roster']['path'])
    if digest(path)!=authority['full_roster']['sha256']:
        raise ValueError('Advertised full population changed')
    roster=read(path)
    tokens=[r['scenario_id'] for r in roster]
    original_panel=[r['scenario_id'] for r in anchor_hug.roster()]
    population=defaultdict(list)
    for r in roster:
        population[r['dataset']].append(r['scenario_id'])
    population['previous_32_independently_replayed']=original_panel
    population['outside_404']=[r for r in tokens if r not in set(original_panel)]
    population['all']=tokens
    rows={}
    native={}
    for arm in (*ARMS,*COMPS):
        rows[arm],native[arm]=collect(arm,'full',tokens)
        if arm in COMPS and native[arm]!=authority['comparators'][arm]:
            raise ValueError('The pinned previous comparator changed')
    pairings=[tuple(ARMS),*((a,r) for a in ARMS for r in COMPS)]
    results={}
    for group,selected in population.items():
        results[group]={'HD':{arm:float(np.mean([runs[t]['metrics']['hdscore'] for t in selected])) for arm,runs in rows.items()},
                        'matched':{a+' minus '+b:paired(rows,a,b,selected) for a,b in pairings}}
    gate={}
    original=read(panel.SELECT)
    for arm in ARMS:
        earlier,proved=collect(arm,'gate',original_panel)
        gate[arm]={'accepted':proved,'gate_minus_independent_full_on_same_32':paired(
            {'previous_gate':earlier,'full_32':rows[arm]},'previous_gate','full_32',original_panel)}
    qualified=[k for k in ARMS if results['all']['HD'][k]>=.45]
    summary={'frozen':bind(ROOT/'frozen.json'),'native':native,'results':results,
             'historic_single_panel_nomination':original['full_nomination'],'independent_panel_repeats':gate,
             'qualified_for_same_three_reference_direct':qualified}
    unchanged(ROOT/'accepted.json',summary)
    print(results['all'],qualified,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('register','schedule','full','compare'))
    cli.add_argument('--name',choices=ARMS)
    opt=cli.parse_args()
    if opt.phase=='full':
        launch(opt.name)
    else:
        {'register':register,'schedule':schedule,'compare':compare}[opt.phase]()
