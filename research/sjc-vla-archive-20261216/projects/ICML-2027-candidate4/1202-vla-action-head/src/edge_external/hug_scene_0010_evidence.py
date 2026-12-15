"""Record genuine reused-map variation and causal camera evidence for the extra reconstruction."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from hug_scene_0010 import AUDIT, CONTROL, HARD, HOME, J, LOCK, SCRIPT, SEEDS, TASK, once, read, signed


RUN='c4-e4-hug-scene-0010-recorded-pair'
REPORT=RUN+'-evidence'


def signature(values):
    return hashlib.sha256(json.dumps(values,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def quantities(root):
    complete=read(root/'complete.json')
    expected=1 if complete['engineering'] else len(SEEDS)
    if complete['number_of_reconstructions']!=1 or complete['seed_pairs']!=expected or complete['controller']!=CONTROL:
        raise ValueError('No mixing a single extra reconstruction with the original 436')
    visible={}
    commands={arm:set() for arm in (J,HARD)}
    realized={arm:set() for arm in (J,HARD)}
    output={arm:{} for arm in (J,HARD)}
    for scenario in sorted(complete['official_native_scores']):
        visible[scenario]={}
        for arm in (J,HARD):
            folder=root/'episodes'/arm/scenario
            ident=read(folder/'accepted.json')
            proof=read(folder/'EDGE_TRACE.json')
            trace=proof['steps']
            applied=proof['applied']
            if (ident['trace_sha256']!=signed(folder/'EDGE_TRACE.json')['sha256']
                    or len(trace)!=len(applied) or len(trace)!=ident['frames']):
                raise ValueError('Causal camera/command/control trace changed')
            actions=signature([step['native_plan'] for step in trace])
            path=signature([step['ego_box'] for step in applied])
            commands[arm].add(actions)
            realized[arm].add(path)
            output[arm][scenario]={'actual_command_sha256':actions,'ego_states_sha256':path,'physics_steps':len(trace),
                                  'trace':signed(folder/'EDGE_TRACE.json'),'official_receipt':signed(folder/'COMPLETE.json')}
            visible[scenario][arm]=[{key:step[key] for key in ('timestamp_us','rgb_sha256','camera_ids',
                        'capture_pixels_sha256','camera_capture_offsets_us','ego_history_sha256','aux_sha256')}
                        for step in trace[:4]]
        if visible[scenario][J][0]!=visible[scenario][HARD][0]:
            raise ValueError('Each first closed-loop frame must match both frozen actors')
    audit=read(AUDIT)
    indexed=read(Path(audit['source_camera_index']['path']))
    sample_views={camera: [{k:row[k] for k in ('native_image','timestamp_us','reconstruction_seconds')}
                           for row in source[:4]] for camera,source in indexed.items()}
    out={'native_experiment':signed(root/'complete.json'),'pre_outcome_plan':signed(LOCK),
         'physical_binding':'Official HUGSIM 4Hz and corrected heading on the same reconstructed log',
         'effective_independent_reconstructions':1,'paired_seed_repeats':expected,
         'actual_distinct_issued_commands':{arm:len(values) for arm,values in commands.items()},
         'actual_distinct_ego_trajectories':{arm:len(values) for arm,values in realized.items()},
         'trajectory_uniqueness':'Exact sequence of eight-point real issued poses or executed ego boxes, including length',
         'early_rendered_camera_and_causal_state_hashes':visible,'same_log_raw_exposure_examples':sample_views,
         'original_exposure_index_nearest_time_only':True,'raw_recorded_alignment':audit['camera_exactness'],
         'recorded_camera_seconds':audit['recorded_drive_seconds'],'formal_4hz_cap_seconds':audit['usable_physics_steps_4hz']*.25,
         'traffic_scope':read(LOCK)['agent_motion'],'no_independence_from_repeated_seeds':True,'episode_evidence':output,
         'paired_native_J_minus_hard':complete['paired_mean_J_minus_same_slot_hard']}
    once(root/'matched-evidence.json',out)
    print(json.dumps({k:out[k] for k in ('effective_independent_reconstructions','paired_seed_repeats',
         'actual_distinct_issued_commands','actual_distinct_ego_trajectories','paired_native_J_minus_hard')},ensure_ascii=False),flush=True)


def submit(job):
    proof=HOME/'smoke/matched-evidence.json'
    if read(proof)['paired_seed_repeats']!=1 or read(proof)['effective_independent_reconstructions']!=1:
        raise ValueError('A real independent single-card engineering pair must precede the optional DLC run')
    ids={}
    for label,gpus,cpus,mem,deps in ((RUN,16,80,345,['c4-e4-human-a-narrow-hug436']),(REPORT,0,10,40,[RUN])):
        saved=TASK/'records/edge-cluster/tasks'/f'{label}.json'
        if not saved.is_file():
            cmd=[sys.executable,'-B','src/edge_cluster/submit.py',label,'--job',job,'--group','c4-vla1202-extra-hug-recorded',
                 '--gpus',str(gpus),'--cpus',str(cpus),'--mem',str(mem),'--priority',str(9 if gpus else -11)]
            for dep in deps:
                cmd+=['--after',dep]
            for path in (proof,LOCK):
                cmd+=['--require-input',str(path)]
            for path in (SCRIPT,Path(__file__).resolve(),LOCK,AUDIT):
                cmd+=['--code',str(path)]
            if not gpus:
                cmd+=['--require-input',str(HOME/'full/complete.json')]
            args=[str(SCRIPT),'full'] if gpus else [str(Path(__file__).resolve()),'summarize','--stage','full']
            subprocess.run([*cmd,'--','{python}','-B','-u',*args],cwd=TASK,check=True,capture_output=True,text=True)
        ids[label]=signed(saved)
    once(HOME/'queue.json',{'jobs':ids,'actual_bound_job':job,'physics_worlds':1,'paired_repetitions':len(SEEDS),
          'native_traces_keep_existing_436_unchanged':True,'engineering_pair':signed(proof)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('summarize','submit'))
    parser.add_argument('--stage',choices=('smoke','full'),default='full')
    parser.add_argument('--job',choices=('dlc1y655hnd6ohva','dlch36bkb1sl1c3u'))
    args=parser.parse_args()
    if args.action=='submit':
        if not args.job:
            raise ValueError('Bind the actual authorized old node explicitly without preempting an existing run')
        submit(args.job)
    else:
        quantities(HOME/args.stage)
