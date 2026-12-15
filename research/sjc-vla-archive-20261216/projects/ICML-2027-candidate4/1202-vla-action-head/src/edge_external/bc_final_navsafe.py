"""Run the delivered three-BC stage B on the original 280 physical NavSafe cases."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from queue import Empty, Queue
import socket
import subprocess
import sys
from unittest.mock import patch

import gtrs_teacher_navsafe as native
import navsafe_balanced as balanced
import navsafe_runner as renderer
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from interleave_campaigns import NAV_SRC
from policy import DELIVERY, HERE, RUNTIME
from promote_navsafe_balanced import task_file
from submit_campaign import SECOND_DLC, submit
from ungated_results import NAV_CASES

NAME='bc-mean-joint-a33'
BASE=TASK/'runtime/edge-target-explore/anchor-probe'
SOURCE=BASE/'NAVTEST'
HUG_ARM='anchor-'+NAME
HUG=TASK/'runtime/edge-evening/hugsim/corrected_heading_v1'/HUG_ARM/'full/complete.json'
ENTRY=TASK/'runtime/edge-evening/policies/anchor-bc-mean-joint-a33/hug-entry.json'
HOME=RUNTIME/'navsafe/bc-final-b'
LOCK=HOME/'actor.json'
READY=HOME/'B-eligible.json'
QUEUE=HOME/'shared-schedule.json'
SCRIPT=HERE/'bc_final_navsafe.sh'
ADAPTER=('bc_final_navsafe.py','bc_final_navsafe_scene.py','bc_final_navsafe.sh',
         'gtrs_teacher_navsafe.py','local_c4_entry.py','actor_extension.py')
RULE={'column':'joint','epsilon':.008,'alpha':1/3,'reference':'bc-mean'}
PRIOR_TASKS=('c4-e4-navsafe-stage-b-v2-e80-a50-matched-full-v1',
             'c4-e4-navsafe-gtrs-final-eligible-matched-full-v1')


def store(path,value):
    if path.is_file() and read(path)!=value:
        raise ValueError(f'Previously frozen identity differs: {path}')
    if not path.exists():
        write(path,value)


def setup():
    control=read(ENTRY)
    actor,config=(Path(control[k]) for k in ('plugin','weights'))
    for k,path in zip(('plugin','weights'),(actor,config),strict=True):
        verify(path,control[k+'_sha256'])
    if read(config)['rule']!=RULE or len(read(config)['reference_weights'])!=3:
        raise ValueError('Delivery B must use the same three BC heads and joint .008 one-third rule')
    issued=SOURCE/(NAME+'.json')
    verify(issued,read(SOURCE/'exports.json')['outputs'][NAME])
    arms=[read(SOURCE/proto/'complete.json') for proto in ('v1','v2')]
    if any(not p['full_split_covered'] or p['scenes']!=12146 or p['predictions'][NAME]['sha256']!=digest(issued) for p in arms):
        raise ValueError('Both native NAVSIM scores must use the same actual issued B commands')
    v1,v2=(p['models'][NAME]['value'] for p in arms)
    if v2<92:
        raise ValueError('Selected B does not meet full native v2 eligibility')
    observed=read(HUG)
    if (observed['scenes'],observed['controller'],observed['arm'])!=(436,'corrected_heading_v1',HUG_ARM):
        raise ValueError('Wrong original corrected-heading G2 B arm')
    for item in (*read(config)['reference_weights'],*read(config)['programs'].values()):
        verify(TASK/item['path'],item['sha256'])
    deps=[actor,config,ENTRY,HUG,issued,*[SOURCE/p/'complete.json' for p in ('v1','v2')],
          *[TASK/r['path'] for r in read(config)['reference_weights']],*[TASK/r['path'] for r in read(config)['programs'].values()]]
    HOME.mkdir(exist_ok=True)
    store(READY,{'role':'final-delivery-B','arm':NAME,'scenes':12146,'v1':v1,'v2':v2,'rule':RULE,
                 'same_prediction_sha256':digest(issued),'source_hug_case_count':436,
                 'corrected_hug_native_hdscore':observed['scores']['hdscore'],
                 'registration_dependencies':{str(p):digest(p) for p in deps}})
    store(LOCK,{'backbone_sha256':read(DELIVERY/'manifest.json')['frozen_g2_checkpoint_sha256'],
                'arms':{NAME:{'plugin':native.local.reference(actor),'checkpoint':native.local.reference(config),
                              'dependencies':[native.local.reference(p) for p in (*deps,READY)]}},
                'registration':'Latest stage delivery B. No target-dependent readout selection or HUG score threshold.'})
    reference=read(native.ROOT/'freeze.json')
    store(HOME/'freeze.json',{**reference,'frozen_weights':native.identities()})
    previous=read(balanced.FORECAST)
    store(HOME/'schedule.json',{**previous,'phase_freeze_sha256':digest(HOME/'freeze.json')})
    # Source frame risk comes from the preselected positive and control policies, independently of this actor.
    inherited=read(RUNTIME/'navsafe/registered-transfer/target-v2-e80-a50/shared-tail-scheduling.json')
    benchmark=previous['layouts']['4']['shards']
    paired={}
    for i in (0,2):
        partitions={NAV_CASES[j+1]:benchmark[j] for j in (i,i+1)}
        members={t for rows in partitions.values() for t in rows}
        if len(members)!=132:
            raise ValueError('The physical scheduler changed the original 66+66 membership')
        if i==2:
            order=inherited['order']
            if set(order)!=members:
                raise ValueError('Inherited source-counterpart ordering cannot change scenes')
        else:
            original=previous['scene_history_length_frames']
            order=sorted(members,key=lambda t:(-original[t],t))
        paired[str(i)]={'groups':partitions,'order':order}
    store(QUEUE,{'status':'ORIGINAL_FOUR_66_IDENTITIES_TWO_SHARED_SINGLE_EPISODE_PER_PPU_POOLS',
                 'original_schedule':digest(HOME/'schedule.json'),'primary_freeze':digest(HOME/'freeze.json'),
                 'pairs':paired,'borrowed_sealed_tail_order':digest(RUNTIME/'navsafe/registered-transfer/target-v2-e80-a50/shared-tail-scheduling.json')})


def pooled(options):
    frozen=read(HOME/'freeze.json')
    contract=read(QUEUE)
    group=contract['pairs'][str(options.shard)]
    if (contract['original_schedule']!=digest(HOME/'schedule.json') or contract['primary_freeze']!=digest(HOME/'freeze.json')
            or socket.gethostname()!=SECOND_DLC+'-master-0' or options.arms!=[NAME]
            or frozen['frozen_weights']!=native.identities()
            or any(digest(p)!=sha for p,sha in frozen['sources_sha256'].items())):
        raise ValueError('Changed actual camera, controller, backbone or one-lane allocation')
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:
        raise ValueError('A shared work queue still requires sixteen distinct physical lanes')
    by_token={r['token']:r for r in frozen['rows']}
    dirs={t:HOME/s for s,members in group['groups'].items() for t in members}
    work=Queue()
    for token in group['order']:
        work.put_nowait(token)

    def lane(item):
        rank,gpu=item
        while True:
            try:
                token=work.get_nowait()
            except Empty:
                return
            renderer.settle(dirs[token],by_token[token],NAME,gpu,rank,False)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lane,enumerate(devices)))
    for name,members in group['groups'].items():
        write(HOME/name/'accepted.json',{'status':'VERIFIED_REAL_NAVSAFE_ROLLOUTS','mode':'full','arms':[NAME],
               'scenes':sorted(members),'devices':devices,'hostname':socket.gethostname(),
               'freeze_sha256':contract['primary_freeze'],'schedule_sha256':contract['original_schedule'],
               'shared_pool_sha256':digest(QUEUE)})


def launch(args):
    class Driver:
        STDOUT=subprocess.STDOUT
        @staticmethod
        def run(command,**kwargs):
            if Path(command[0])!=HERE/'gtrs_teacher_navsafe.sh':
                raise ValueError('Modified expected renderer entry')
            return subprocess.run([SCRIPT,*command[1:]],**kwargs)
    with patch.object(native,'subprocess',Driver), patch.object(balanced,'launch',pooled if args[0]=='balanced' else balanced.launch):
        native.run(args)


def stage():
    setup()
    evidence=HOME/'dsw-v1/matched-input-dsw.json'
    if read(evidence)['actor']!=digest(LOCK) or not read(evidence)['verified_after_handoff']:
        raise ValueError('Missing latest delivery B DSW exact causal-input and native LQR physical handoff')
    gates=[evidence,READY,LOCK,HOME/'freeze.json',HOME/'schedule.json',QUEUE]
    codes=[HERE/f for f in dict.fromkeys((*NAV_SRC,*ADAPTER,'navsafe_expert_comparison.py','navsafe_hard_reference.py','ungated_results.py'))]
    command=['{python}','-B','src/edge_external/bc_final_navsafe.py']
    ids={}
    def register(key,args,deps,gpu):
        task='c4-e4-navsafe-bc-final-b-'+key
        if not task_file(task).is_file():
            submit(task,[*command,*args],codes,gpus=gpu,priority=-11 if gpu else -18,
                   job=SECOND_DLC,deps=deps,gates=gates)
        ids[task]=digest(task_file(task))
        return task
    first=register('gate-v1',['gate',NAV_CASES[0],'--arms',NAME],PRIOR_TASKS,16)
    gate=register('matched-gate-v1',['aggregate','gate'],[first],0)
    pools=[register(f'pooled-{i:02}-{i+1:02}-v1',['balanced',NAV_CASES[i+1],'--shard',i],[gate],16) for i in (0,2)]
    register('matched-full-v1',['aggregate','full'],pools,0)
    write(HOME/'queue.json',{'arm':NAME,'scope':'Two existing full NavSafe campaigns have scheduling preference. No HUG score gate.',
          'binding':SECOND_DLC,'scene_count':280,'tasks':ids,'registered_utc':utc(),
          'native_result':str(HOME/'matched-full/complete.json')})


if __name__=='__main__':
    command,*args=sys.argv[1:]
    with patch.multiple(native,ARM=NAME,ARMS=(NAME,),ADAPTER=ADAPTER,NAV=HOME,NATIVE=HOME,LOCK=LOCK):
        if command=='setup':
            setup()
        elif command=='actor':
            with patch.multiple(native.local,LOCK=LOCK,ARMS=(NAME,)):
                native.local.actor('navsafe',args)
        elif command=='smoke-proof':
            native.check_smoke()
        elif command=='stage':
            stage()
        elif command=='aggregate':
            native.aggregate(args[0])
        else:
            launch([command,*args])
