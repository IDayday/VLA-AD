"""Condition a single narrow-margin human A rollout on preceding native results."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from unittest.mock import patch

from human_a_narrow_margin import ACTOR, HOME, PRIOR, PROPOSALS, TASK, fixture
from anchor_explore import read, unchanged
from bc_expand import bind
import human_a_v1_hug_dispatch as earlier
from navhard_selector_actor import checked


HUG = earlier.HUG_ROOT
AUTHORITY = HOME/'closure-authority.json'
OVERLAY = HOME/'simulator-actor-overlay.json'
FIRST_A = 'human-six-e10-a25'
PROGRAM = Path(__file__).resolve()
OLD = ('dlc1y655hnd6ohva','dlch36bkb1sl1c3u')
NEW = ('dlcxixhcbhkobgqd','dlc11yqzgrwk2fdt','dlcjguzuzzb9f98u')
MAIN_POOL = TASK.parents[1]/'compute-pool/pools/main'
SCOPED_POOL = TASK/'runtime/edge-external/dlc-dec07-production'


def status():
    qualified = HOME/'v1-accepted.json'
    if not qualified.is_file():
        return {'action':'wait_full_native_v1'}
    results = read(qualified)
    label = results['pre_registered_selection']
    if label is None:
        return {'action':'close_without_additional_external_evaluation','reason':'neither new A has v1 >= 94','native_v1':bind(qualified)}
    nomination = 'human-six-'+label
    if label not in PROPOSALS or results['physically_scored'][label]['value']<94:
        raise ValueError('Unexpected selection bypassed full native v1')
    gate = earlier.closure_gate()
    evidence = {'native_v1':bind(qualified),'candidate':nomination,'earlier_complete_closure':gate}
    if gate['action']!='eligible_for_one_A_HUG':
        return {'action':'close_without_additional_external_evaluation','reason':gate['action'],**evidence}
    hard_ns = earlier.NAVSAFE/'human-hard-b/matched-with-b/complete.json'
    if hard_ns.is_file():
        native = earlier.native_navsafe(hard_ns,earlier.HARD_B)
        evidence['qualified_hard_B_NavSafe'] = native
        if native['DS']>=70:
            return {'action':'close_without_additional_external_evaluation','reason':'qualified hard B reached NavSafe 70',**evidence}
    registered = read(PRIOR/'v1-accepted.json')
    if registered['full_nomination']!=FIRST_A or registered['NAVTEST_v1'][registered['name']]['value']<94:
        raise ValueError('The earlier alpha=.25 A needs its own matching v1 qualification')
    if (HUG/FIRST_A/'full/complete.json').is_file():
        a = earlier.native_hug(FIRST_A)
        evidence['earlier_same_human_A_alpha_1_4'] = a
        if a['HD']>=.45:
            return {'action':'close_without_additional_external_evaluation','reason':'earlier alpha=1/4 A reached HUG .45',**evidence}
    else:
        return {'action':'wait_earlier_real_A_436',**evidence}
    completed = gate['actual_qualified_B_HUG']
    if any(arm not in completed for arm in (earlier.BOUNDED_B,earlier.ENDPOINT_B)):
        return {'action':'wait_earlier_B_436',**evidence}
    return {'action':'eligible_for_external_prerequisites','single_native_candidate':nomination,**evidence}


def authority():
    decision = status()
    if decision['action']!='eligible_for_external_prerequisites':
        raise ValueError('Additional external evaluation is not eligible: '+decision['action'])
    qualification = read(HOME/'v1-accepted.json')
    label = qualification['pre_registered_selection']
    arm = decision['single_native_candidate']
    weights = qualification['selected_checkpoint']
    actor = qualification['selected_actor']
    checked(actor)
    forecast = qualification['new_predicted_commands'][label]
    fixture({name:read(checked(qualification['new_predicted_commands'][name])) for name in PROPOSALS})
    proof = {'full_nomination':arm,'exact_policy':weights,'actor':actor,'v1_reference_pose_file':forecast,
             'qualified_v1':decision['native_v1'],'exact_single_frame_fixture':bind(HOME/'export-fixture.json')}
    unchanged(AUTHORITY,proof)
    unchanged(OVERLAY,{'models':{arm:{'kind':'custom','method':arm,'weights':str(checked(weights)),
              'weights_sha256':weights['sha256'],'plugin':str(ACTOR),'plugin_sha256':actor['sha256']}}})
    unchanged(HOME/'hug-proofs'/f'{arm}.json',{'checkpoint':weights['sha256'],'actor':actor['sha256'],
              'same_native_fixture':proof['exact_single_frame_fixture']})
    return proof


def waymo():
    proof = authority()
    arm = proof['full_nomination']
    out = TASK/'runtime/edge-waymo'
    heads = out/'extensions/heads'
    weight = checked(proof['exact_policy'])
    options = ['--weights',str(weight),'--program',str(ACTOR),'--proof',str(AUTHORITY),'--weight-sha',proof['exact_policy']['sha256']]
    for phase, extra in (('freeze',options),('infer',[]),('score',[])):
        if status()['action']!='eligible_for_external_prerequisites':
            return
        subprocess.run(['bash','src/edge_waymo/run_extension.sh',phase,arm,*extra],cwd=TASK,check=True)
    def reference(path):
        return {'path':str(path),'sha256':bind(path)['sha256']}

    destination = heads/arm/'dlc'
    native = destination/'accepted.json'
    accounting = read(native)
    predictions = destination/'predicted.json'
    orig = out/'dlc/accepted.json'
    features = out/'extensions/dlc/features-complete.json'
    rows = destination/'row-scores.json'
    if (accounting['status']!='WOD_EXTENSION_PAIRED_ACCEPTED' or accounting['arm']!=arm
            or accounting['base_acceptance']!=reference(orig)
            or accounting['row_scores']!=reference(rows) or accounting['protobuf']!=reference(destination/'validation.pb')
            or accounting['predictions']!=reference(predictions)
            or read(predictions)['paired_feature_manifest']!=reference(features)):
        raise ValueError('Waymo native protobuf, issued commands, frame scores and reference observations must all agree')
    ratings = read(rows)['rfs']
    if len(ratings)!=479 or set(ratings)!=set(read(out/'freeze.json')['targets']):
        raise ValueError('Use one full physically accepted Waymo observation roster for the selected A')
    args = read(heads/arm/'freeze.json')
    if args['weights']['sha256']!=proof['exact_policy']['sha256'] or args['program']['sha256']!=proof['actor']['sha256']:
        raise ValueError('Waymo actor identity changed after v1 native qualification')
    unchanged(HOME/'waymo-accepted.json',{'authority':bind(AUTHORITY),'actual_frames':479,
              'native':bind(native),'official_results':accounting['results'],
              'observations':bind(features)})


def run_locked(stage, job=None):
    if stage=='full':
        decision = status()
        if decision['action']=='close_without_additional_external_evaluation':
            unchanged(HOME/'full-skipped.json',decision)
            return
        if (not job or socket.gethostname()!=job+'-master-0'
                or os.environ.get('COMPUTE_POOL_NODE')!=socket.gethostname()
                or os.environ.get('COMPUTE_POOL_TASK') not in ('c4-e4-human-a-narrow-hug436','c4-dec07-human-a-narrow-hug436')):
            raise ValueError('A single full execution must be bound to one available authorized physical node')
    proof = authority()
    arm = proof['full_nomination']
    if stage=='full':
        if (HUG/arm/'full/complete.json').is_file():
            earlier.native_hug(arm)
            return
        ready = read(HOME/'real-dsw-ready.json')
        if (ready['native']!=bind(HUG/arm/'smoke/complete.json') or ready['authority']!=bind(AUTHORITY)
                or read(HOME/'waymo-accepted.json')['authority']!=bind(AUTHORITY)):
            raise ValueError('The actual same actor requires its real single PPU and full official Waymo admission')
        unchanged(HOME/'full-dispatch.json',{'job':job,'authority':bind(AUTHORITY),'decision':status(),
                  'waymo':bind(HOME/'waymo-accepted.json'),'dsw':bind(HOME/'real-dsw-ready.json')})
    anchor = earlier.anchor_hug
    with (patch.object(anchor,'ROOT',HOME),patch.object(anchor,'model',lambda name:(name,checked(proof['exact_policy']))),
          patch.object(anchor,'ACTOR',ACTOR),patch.object(anchor,'SELECTION',AUTHORITY),patch.object(anchor.hug,'FROZEN',OVERLAY)):
        anchor.launch(arm,stage)
    if stage=='smoke':
        native = HUG/arm/'smoke/complete.json'
        row = read(native)
        if (row['scenes'],row['devices'],row['controller'])!=(1,1,'corrected_heading_v1'):
            raise ValueError('Admission needs the actual single-PPU rollout under the correct heading controller')
        unchanged(HOME/'real-dsw-ready.json',{'native':bind(native),'authority':bind(AUTHORITY)})


def run(stage, job=None):
    with (HOME/'one-native-execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_locked(stage,job)


def report():
    if (HOME/'full-skipped.json').is_file():
        return
    proof = read(AUTHORITY)
    arm = proof['full_nomination']
    outcome = earlier.pair_native(arm,proof,(earlier.OLD_A,FIRST_A,earlier.INCUMBENT_B,'expert','anchor-bc-mean-pure-control'))
    unchanged(HOME/'HUG-accepted.json',{'authority':bind(AUTHORITY),**outcome})


def stage_queue(action, job=None):
    """Sign the next eligible stage on a chosen available production node."""
    proof = authority()
    if action=='full' and (not job or job not in (*OLD,*NEW)):
        raise ValueError('Full HUGSIM requires the explicitly assigned production node')
    external = ['waymo-accepted.json','real-dsw-ready.json'] if action=='full' else []
    needs = [AUTHORITY,*[HOME/name for name in external]]
    if any(not path.is_file() for path in needs):
        raise ValueError('The chosen actor needs its actual required prerequisites before signing')
    dependencies = [PROGRAM,ACTOR,AUTHORITY,OVERLAY,checked(proof['exact_policy']),checked(proof['qualified_v1']),
                    earlier.anchor_hug.PROGRAM,Path(earlier.__file__)]
    scope = job in NEW
    pool = SCOPED_POOL if scope else MAIN_POOL
    prefix = 'c4-dec07-human-a-narrow-' if scope else 'c4-e4-human-a-narrow-'
    definitions = {'waymo':('waymo-native',0,15,100), 'full':('hug436',16,80,345), 'report':('report',0,10,40)}
    counts = ('full','report') if action=='full' else ('waymo',)
    with (HOME/'queue-signing.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        other = MAIN_POOL if scope else SCOPED_POOL
        other_id = ('c4-e4' if scope else 'c4-dec07')+'-human-a-narrow-'+definitions[action][0]
        if (other/'tasks'/f'{other_id}.json').is_file() or (other/'claims'/other_id).exists():
            raise ValueError('This external evaluation already has a production definition')
        written = {}
        for phase in counts:
            name,gpu,cpus,mem = definitions[phase]
            ident = prefix+name
            task = pool/'tasks'/f'{ident}.json'
            if not task.is_file():
                priority = {'waymo':-33,'full':-17,'report':-16}[phase]
                opts = ['--gpus',str(gpu),'--cpus',str(cpus),'--priority',str(priority)]
                if job:
                    opts+=['--job',job]
                if phase=='report':
                    opts+=['--after',prefix+'hug436']
                for path in needs:
                    opts+=['--require-input',str(path)]
                for path in dependencies:
                    opts+=['--code',str(path)]
                args = [phase,'--job',job] if phase=='full' else [phase]
                if scope:
                    cmd = ['src/edge_cluster/expansion_dec07.py','submit','--id',ident,'--program',str(PROGRAM),'--memory',str(mem),
                           *opts,'--',*args]
                else:
                    cmd = ['src/edge_cluster/submit.py',ident,'--group','c4-vla1202-human-a-narrow-external','--mem',str(mem),
                           *opts,'--','{python}','-B',str(PROGRAM),*args]
                subprocess.run([sys.executable,'-B',*cmd],cwd=TASK,check=True,capture_output=True,text=True)
            contents = read(task)
            if contents['resources']['gpus']!=gpu or (phase=='full' and contents['argv'][-3:]!=['full','--job',job]):
                raise ValueError('The existing actor launch did not match this signed request')
            written[ident] = bind(task) if task.is_relative_to(TASK) else {
                'public_spec':str(task),'project_receipt':bind(TASK/'records/edge-cluster/tasks'/f'{ident}.json')}
        receipt = 'waymo-recovery-public-queue.json' if action=='waymo' else 'full-public-queue.json'
        unchanged(HOME/receipt,{'job':job,'authority':bind(AUTHORITY),'tasks':written})
        return {'staged':list(written),'job':job}


def after_preceding_hug():
    decision = status()
    if decision['action']=='eligible_for_external_prerequisites':
        unchanged(HOME/'preceding-closure-disposition.json',decision)
        return stage_queue('waymo')
    if decision['action']=='close_without_additional_external_evaluation':
        unchanged(HOME/'preceding-closure-disposition.json',decision)
    return decision


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('status','waymo','smoke','full','report','stage-waymo','stage-full','after-preceding-hug'))
    parser.add_argument('--job')
    args = parser.parse_args()
    if args.action in ('smoke','full'):
        run(args.action,args.job)
    else:
        result = (stage_queue(args.action.removeprefix('stage-'),args.job) if args.action.startswith('stage-') else
                  {'status':status,'waymo':waymo,'report':report,'after-preceding-hug':after_preceding_hug}[args.action]())
        if result is not None:
            print(json.dumps(result,ensure_ascii=False),flush=True)
