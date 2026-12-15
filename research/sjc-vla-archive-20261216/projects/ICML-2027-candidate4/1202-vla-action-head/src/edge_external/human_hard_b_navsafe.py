"""Register the shared-human .004 hard-v2 B for the original 280 NavSafe worlds."""

from pathlib import Path
import sys
from unittest.mock import patch

import bc_final_navsafe as shared
import gtrs_teacher_navsafe as native
import human_final_a_navsafe as base
import six_final_a_navsafe as paired
from gtrs_teacher_source import TASK, digest, read, utc, write
from interleave_campaigns import NAV_SRC
from policy import HERE, RUNTIME
from promote_navsafe_balanced import task_file
from submit_campaign import DLC, SECOND_DLC, submit


NAME = 'human-v2-e40-a00'
OLD_NAME = 'v2-e40-a00'
PREFIX = 'c4-e4-navsafe-human-hard-b-'
HUG_JOB = 'c4-e4-human-v2-reactive-transfer-hug-hard-h36'
HUG = TASK/'runtime/edge-evening/hugsim/corrected_heading_v1'/NAME/'full'
SOURCE = TASK/'runtime/edge-target-explore/human-v2-reactive-transfer'
TARGET = TASK/'src/edge_target_explore'
HOME = RUNTIME/'navsafe/human-hard-b'
TRANSFER = HOME/'live-identity.json'
READY = HOME/'B-eligible.json'
LOCK = HOME/'actor.json'
QUEUE = HOME/'shared-schedule.json'
DSW = HOME/'dsw-exact-complete.json'
APPROVED = HOME/'full-264-release.json'
PLAN = TASK/'research/edge-external-human-hard-b-navsafe.md'
ADAPTER = ('human_hard_b_navsafe.py','human_hard_b_navsafe_scene.py','human_hard_b_navsafe.sh',
           'human_final_a_navsafe.py','six_final_a_navsafe.py','bc_final_navsafe.py','gtrs_teacher_navsafe.py',
           'local_c4_entry.py','actor_extension.py')
A_POOL = tuple(base.BASE+f'pooled-{i:02}-{i+1:02}-v1' for i in (0,2))
CASES = native.CASES
POOL_NODES = dict(base.POOL_NODES)


def identity():
    HOME.mkdir(exist_ok=True, parents=True)
    selection_path = SOURCE/'selection.json'
    record = read(selection_path)['exact_roles'][NAME]
    if not record['B_dual_eligible']:
        raise ValueError('Need the actual preserved combined v2 and NavHard eligibility')
    entry = paired.project_file(record['HUG_entry'])
    policy = paired.project_file(record['policy'])
    shared_policy = read(policy)
    live = read(entry)
    plugin = Path(live['plugin'])
    if (live['method']!=NAME or policy!=Path(live['weights']) or live['weights_sha256']!=record['policy']['sha256']
            or digest(plugin)!=live['plugin_sha256']
            or shared_policy['readout']!={'alpha':0.0,'epsilon':.004,'score_columns':['v2']}):
        raise ValueError('The exact fixed .004 alpha-zero B actor must travel unchanged')
    native_v2, native_hard = [paired.project_file(record[k]) for k in ('v2_receipt','NavHard_receipt')]
    output = {k:paired.project_file(record[k]) for k in ('TEST','NAVHARD')}
    for path,predicted,score_name,expected,groups,minimum in (
            (native_v2,'TEST','v2',12146,None,92),
            (native_hard,'NAVHARD','NavHard',5912,225,45)):
        official = read(path)
        if (not official['full_split_covered'] or official['scenes']!=expected or official['groups']!=groups
                or official['predictions'][OLD_NAME]['sha256']!=record[predicted]['sha256']
                or official['models'][OLD_NAME]['value']!=record[score_name] or record[score_name]<minimum):
            raise ValueError('Do not mix actors or native reporting protocols')
    numeric = paired.project_file(shared_policy['numeric_assets'])
    current_A = read(RUNTIME/'navsafe/human-final-a/A-eligible.json')
    original_B = read(paired.B/'actor.json')
    common = read(numeric)
    if (shared_policy['numeric_assets']!=current_A['same_B_reference_and_proposal_assets']
            or len(common['human_reference_weights'])!=3 or not common['human_reference_weights_only']
            or common['human_reference_weights']!=current_A['human_reference_weights']
            or original_B['backbone_sha256']!=current_A['backbone_sha256']):
        raise ValueError('Need the same existing human weights, six proposals and G2 as A and the prior B')
    original_proofs = [numeric,paired.project_file(shared_policy['implementation']),native_v2,native_hard,selection_path,
                       *output.values(),entry,policy]
    transfer = {'arm':NAME, 'HUG_exact_live_entry':record['HUG_entry'],'weights':record['policy'],
                'actor':native.local.reference(plugin),'v2':record['v2'],'NavHard':record['NavHard'],
                'numeric_assets':shared_policy['numeric_assets']}
    shared.store(TRANSFER, transfer)
    shared.store(READY, {'role':'B','enum':NAME,'NAVTEST_v2':record['v2'],'NavHard':record['NavHard'],
          'actual_forecasts':{k:record[k] for k in output},'B_exact_runtime_identity':native.local.reference(TRANSFER),
          'shared_recorded_human_BC':common['human_reference_weights'],'formal_runs_full_n':{'v2':12146,'NavHard':5912,'groups':225}})
    shared.store(LOCK, {'backbone_sha256':original_B['backbone_sha256'],
        'arms':{NAME:{'plugin':native.local.reference(plugin),'checkpoint':native.local.reference(policy),
                      'dependencies':[native.local.reference(p) for p in (*original_proofs,TRANSFER,READY)]}}})
    start = read(paired.ROOT/'freeze.json')
    prior = RUNTIME/'navsafe/human-final-a'
    inherited = read(prior/'shared-schedule.json')
    if inherited['primary_freeze']!=digest(prior/'freeze.json') or inherited['original_schedule']!=digest(prior/'schedule.json'):
        raise ValueError('The already frozen team 280 dispatch order must stay unchanged')
    shared.store(HOME/'freeze.json', {**start, 'frozen_weights':native.identities()})
    shared.store(HOME/'schedule.json', {**read(prior/'schedule.json'),'phase_freeze_sha256':digest(HOME/'freeze.json')})
    shared.store(QUEUE, {**inherited,'original_schedule':digest(HOME/'schedule.json'),'primary_freeze':digest(HOME/'freeze.json'),
        'identical_A_dispatch':digest(prior/'shared-schedule.json')})


def register():
    if not read(DSW)['same_plan_bitwise']:
        raise ValueError('Need the actual single-card observation/action/control handoff')
    read(task_file(HUG_JOB))
    for after in A_POOL:
        read(task_file(after))
    files = [HERE/name for name in dict.fromkeys((*NAV_SRC,*ADAPTER,'navsafe_expert_comparison.py',
             'navsafe_hard_reference.py','source_clearance_screen.py'))]
    files += [PLAN,TRANSFER,READY,paired.project_file(read(TRANSFER)['actor']),paired.project_file(read(TRANSFER)['weights'])]
    must = [DSW,LOCK,READY,QUEUE,HOME/'freeze.json',HOME/'schedule.json']
    ids = {}

    def queue(key,args,after,gpu,gates=(),node=SECOND_DLC):
        ident = PREFIX+key
        if not task_file(ident).is_file():
            submit(ident,['{python}','-B','src/edge_external/human_hard_b_navsafe.py',*args],files,gpus=gpu,
                   priority=-8 if gpu else -7,deps=after,gates=[*must,*gates],job=node)
        ids[ident] = digest(task_file(ident))
        return ident

    gate = queue('gate-v1',['gate-native'],(HUG_JOB,*A_POOL),16,(HUG/'complete.json',HUG/'protocol.json'))
    late = [queue(f'pooled-{i:02}-{i+1:02}-v1',['balanced',CASES[i+1],'--shard',str(i)],(gate,),16,
                  (APPROVED,HOME/'matched-gate/complete.json'),node) for i,node in POOL_NODES.items()]
    native_full = queue('matched-full-v1',['aggregate','with-b'],(*late,paired.B_FULL),0)
    write(HOME/'queue.json', {'arm':NAME,'team_roster':280,'scope':'fixed16 scientific engineering only. 264 require retained B and release authority.',
          'first_HUG_prerequisite':HUG_JOB,'respect_original_future_A_gpu_jobs':A_POOL,'production_gpu_nodes':POOL_NODES,
          'existing_same_human_baseline_results':paired.B_FULL,'full_264_authority':str(APPROVED),
          'native_full_result':str(HOME/'matched-with-b/complete.json'),'full_native_task':native_full,'time':utc(),'tasks':ids})


if __name__ == '__main__':
    op,*args = sys.argv[1:]
    with (patch.multiple(native,ARM=NAME,ARMS=(NAME,),NAV=HOME,NATIVE=HOME,LOCK=LOCK,ADAPTER=ADAPTER),
          patch.multiple(shared,NAME=NAME,HOME=HOME,READY=READY,LOCK=LOCK,QUEUE=QUEUE,SCRIPT=HERE/ADAPTER[2],
                         digest=lambda path:digest(Path(path))),
          patch.multiple(base,NAME=NAME,HOME=HOME,READY=READY,TRANSFER=TRANSFER,LOCK=LOCK,DSW=DSW,HUG=HUG,POOL_NODES=POOL_NODES),
          patch.multiple(paired,NAME=NAME,HOME=HOME,READY=READY)):
        if op=='identity':
            identity()
        elif op=='engineering-check':
            base.engineering()
        elif op=='register':
            register()
        elif op=='gate-native':
            base.verify_hug()
            base.devices('gate',SECOND_DLC)
            shared.launch(['gate',CASES[0],'--arms',NAME])
            base.verify_runtime_placement('gate')
            paired.aggregate('gate')
        elif op=='balanced':
            shard = int(args[args.index('--shard')+1])
            node = POOL_NODES[shard]
            base.devices(f'p{shard:02}',node)
            with patch.object(shared,'SECOND_DLC',node):
                shared.launch([op,*args])
        elif op=='aggregate':
            base.verify_runtime_placement(args[0])
            paired.aggregate(args[0])
        elif op=='actor':
            with patch.multiple(native.local,LOCK=LOCK,ARMS=(NAME,)):
                native.local.actor('navsafe',args)
        else:
            shared.launch([op,*args])
