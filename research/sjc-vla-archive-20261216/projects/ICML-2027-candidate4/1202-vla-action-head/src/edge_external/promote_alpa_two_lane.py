"""Register the measured two-lane physical gate and replace only still-unclaimed eval875 work."""
import argparse
from datetime import datetime, timezone
import os
import sys

from policy import ARMS, HERE, RUNTIME, TASK, read, sha
sys.path.append(str(HERE.parent))
from alpasim_contract import write
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from submit_campaign import DLC, submit


ROOT = RUNTIME/'alpasim'
DOUBLE = 'c4-e4-alpa-two-lane-gate-v1'
ORIGINAL_RPC = 'c4-e4-alpa-paired-gate-v1-rpc'
ORIGINAL_GATE = 'c4-e4-alpa-paired-gate-v1'
AGGREGATE = 'c4-e4-alpa-paired-aggregate-v1'
ARCHIVE = TASK/'records/edge-cluster/edge-external-alpa-two-lane-archive'
BOTH = tuple(ARMS[:2])


def sources():
    return [HERE/name for name in ('alpa_16card_two_lane.sh','alpa_16card_two_lane.py','alpa_two_lane.py','alpa.sh',
                                  'alpa_runner.py','alpa_policy_server.py','policy.py','promote_alpa_two_lane.py',
                                  'promote_navsafe_balanced.py','submit_campaign.py')]


def submit_gate():
    short = ROOT/'two-lane-dsw-full-v1'
    physical = ROOT/'paired-gate-v1/native-rpc-proof.json'
    proof, timing = short/'official-evaluator-comparison.json', short/'comparison.json'
    dsw, elapsed = read(proof), read(timing)
    if (not dsw['same_native'] or not dsw['matches_all_native_score_fields'] or not dsw['full_steps'] or not dsw['mixed_scenes']
            or elapsed['serial_over_parallel_end_to_end'] <= 1):
        raise ValueError('The complete distinct-scene DSW paired workload must be equivalent and faster')
    submit(DOUBLE,['bash','src/edge_external/alpa_16card_two_lane.sh','gate','two-lane-gate-v1','--promote-after-pass'],sources(),gpus=16,
           priority=-10,deps=[ORIGINAL_RPC],gates=[proof, timing, physical],job=DLC)


def promote():
    path=ROOT/'two-lane-gate-v1/accepted.json'
    proof=read(path)
    if proof['status']!='EQUIVALENT_TWO_LANE_FASTER' or proof['physical_gpu_count']!=16 or proof['paired_scenes']!=32 or proof['speedup']<=1:
        raise ValueError('The assigned DLC has no full-duration speed and equality gate')
    originals=[f'c4-e4-alpa-paired-shard-{j:02}-v1' for j in range(4)]
    changes=[index for index,ident in enumerate(originals) if task_file(ident).is_file() and unclaimed(ident)]
    if not changes:
        return None
    if not unclaimed(AGGREGATE):
        raise ValueError('Leave the active AlpaSim scorer untouched')
    archival=[*(originals[index] for index in changes),AGGREGATE]
    bindings={ident:sha(task_file(ident)) for ident in archival}
    if any(sha(SPECS/f'{ident}.json')!=sig or read(task_file(ident))['group']!='c4-vla1202-edge' for ident,sig in bindings.items()):
        raise ValueError('Original queue definitions changed or have different ownership')
    ARCHIVE.mkdir(exist_ok=False)
    kept={index:originals[index] for index in range(4) if index not in changes}
    replacements={}
    try:
        for index in changes:
            ident=f'c4-e4-alpa-two-lane-shard-{index:02}-v2'
            label=f'two-lane-shard-{index:02}-v2'
            submit(ident,['bash','src/edge_external/alpa_16card_two_lane.sh','full',label,'--shard',index,'--shards',4],
                   sources(),gpus=16,priority=-7,deps=[DOUBLE],gates=[path],job=DLC)
            replacements[index]=ident
        for ident in reversed(archival):
            if not unclaimed(ident) or sha(task_file(ident))!=bindings[ident]:
                raise ValueError(f'AlpaSim work was claimed before replacement: {ident}')
            os.rename(task_file(ident),ARCHIVE/f'{ident}.json')
        dependencies={**kept,**replacements}
        roots=[ROOT/(f'two-lane-shard-{i:02}-v2' if i in changes else f'paired-shard-{i:02}-v1') for i in range(4)]
        submit(AGGREGATE,['bash','src/edge_external/alpa.sh','aggregate',ROOT/'paired-aggregate-v1','--arms',*BOTH,
                          '--batches',ROOT/'paired-gate-v1',*roots],sources(),gpus=0,priority=-6,
               deps=[ORIGINAL_GATE,*(dependencies[i] for i in range(4))],job=DLC)
    except BaseException:
        for ident in replacements.values():
            if unclaimed(ident) and task_file(ident).is_file():
                os.rename(task_file(ident),ARCHIVE/f'{ident}.replacement.json')
        for ident in archival:
            path=ARCHIVE/f'{ident}.json'
            if path.is_file() and not task_file(ident).exists() and unclaimed(ident):
                copy_exact(path,task_file(ident))
                copy_exact(path,SPECS/f'{ident}.json')
        raise
    if any(sha(ARCHIVE/f'{ident}.json')!=signature for ident,signature in bindings.items()):
        raise ValueError('Original queue bytes did not survive the archive')
    result={'time_utc':datetime.now(timezone.utc).isoformat(),'original_task_sha256':bindings,'physical_gate_sha256':sha(path),
            'active_originals':kept,'replacements':replacements,'preserved_aggregate':AGGREGATE}
    write(ARCHIVE/'receipt.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=('gate','promote'))
    args=parser.parse_args()
    if args.method=='gate':
        submit_gate()
    else:
        result=promote()
        if result is not None:
            print(ARCHIVE/'receipt.json')
