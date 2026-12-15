"""Freeze the phase handoff on the user's actual quota event, without partial scoring."""
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path


T=Path(__file__).resolve().parents[1]
P=Path('/mnt/workspace/compute-pool/pools/main')


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    state=read(T/'records/quota-control-state.json')
    if state['status']!='wind_down' or not state['event']:
        raise ValueError('A phase close requires an actual public watcher stopping event')
    nroot=T/'runtime/navsafe_senior_ppu/runs/formal-s0-v1'
    freeze=nroot/'freeze.json'
    canonical={x['token'] for x in read(freeze)['episodes']}
    trios={}
    for file in (nroot/'episodes').glob('*/trio.json'):
        r=read(file);token=file.parent.name
        if r['token']!=token or token not in canonical or r['freeze_sha256']!=sha(freeze) or not r['all_initial_inputs_exactly_matched']:
            raise ValueError('Unmatched committed NavSafe scenario')
        trios[token]=1
    final_arms=Counter(p.parent.name for p in (nroot/'episodes').glob('*/*/accepted.json'))
    alpa=[]
    for k in range(4):
        root=T/'runtime'/f'alpasim-final875-shard{k:02d}'
        result=P/'results'/f'c4-1202-alpasim875-part{k}.json'
        if result.exists() and read(result)['status']=='COMPLETE':
            ids=[r['clip_id'] for r in read(root/'plan.json')['cases']]
            alpa+=ids
    if len(alpa)!=len(set(alpa)):
        raise ValueError('The AlpaSim paired shards overlap')
    jobs={}
    for f in sorted((P/'tasks').glob('c4-1202-*.json')):
        spec=read(f); key=spec['id']; result=P/'results'/f.name
        if result.exists():
            jobs[key]=read(result)['status']
        elif (P/'claims'/key/'STARTED.json').exists():
            jobs[key]='RUNNING'
        else:
            jobs[key]='PENDING'
    sources=['records/frozen-navsim-paired.json','records/frozen-hug-strict.json','results/qwen-final-v1/complete.json',
             'runtime/executable-witness/panel-2048/summary-verified.json','results/aux-preference-tune/paired.json',
             'runtime/kinematic-cell/panel-512-result/complete.json','runtime/kinematic-cell/panel-2048-result/complete.json',
             'results/first-objective-confirmation/complete.json','results/isolated-extra/complete.json',
             'runtime/lora_vlm_online_levels_16gate/complete.json','runtime/extra_teacher_full_students/matched-exposure.json',
             'runtime/public_planner_teacher/TRAIN-v1/complete.json','results/hugsim-controller-sensitivity/complete.json',
             'records/alpasim-parallel-numeric.json','records/navsafe-s0-two-lane-transition/receipt.json']
    now=datetime.now(timezone.utc)
    result={'snapshot_utc':now.isoformat(),'snapshot_beijing':now.astimezone(timezone(timedelta(hours=8))).isoformat(),
          'quota':state,'ledger_sha256':sha(T/'records/compute-ledger.json'),'second_node':read(T/'records/cloud-queued/STATE.json'),
          'navsafe_complete_paired_scenes':len(trios),'navsafe_committed_arm_files':dict(final_arms),
          'alpasim_complete_paired_scenes':len(alpa),'task_counts':dict(Counter(jobs.values())),
          'running':[k for k,v in jobs.items() if v=='RUNNING'],'pending':[k for k,v in jobs.items() if v=='PENDING'],
          'counted_new_direct_blind_accepts':0,'initial_iterative_reviews':0,
          'evidence_sha256':{x:sha(T/x) for x in sources if (T/x).is_file()}}
    path=T/'records/phase-close.json'
    tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)
    print(result['snapshot_beijing'],result['navsafe_complete_paired_scenes'],len(alpa),result['task_counts'])


if __name__=='__main__':
    main()
