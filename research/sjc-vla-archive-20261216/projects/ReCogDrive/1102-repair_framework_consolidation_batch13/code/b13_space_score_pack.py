"""Pack only unclaimed space FH tasks, preserving their immutable commands."""
from b13_common import *
import argparse


PREPARE = ROOT / 'resources/SPACE_FH_UNCLAIMED_PACK_PREPARE.json'
OUTPUT = ROOT / 'stage3c_space_end_to_end/workflow/combined_scorer_pack_v1'


def run():
    check_code()
    records = read(PREPARE)['held_tasks']
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(devices) == sum(r['descriptor']['resources']['gpu_count'] for r in records)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    children = []
    offset = 0
    for record in records:
        d = record['descriptor']
        owner = read(POOL / 'claims' / record['task'] / 'OWNER.json')
        assert owner['status'] == 'B13_SUPERSEDED_ENGINEERING_HOLD'
        assert not (POOL / 'claims' / record['task'] / 'STARTED.json').exists()
        for path, digest in d['code_dependencies'].items():
            assert sha(path) == digest, path
        assert sha(d['script']) == d['script_sha256']
        n = d['resources']['gpu_count']
        assigned = devices[offset:offset+n]
        offset += n
        log = (OUTPUT / (record['library'] + '.log')).open('x')
        command = [sys.executable, '-u', '-B', d['script'], *d['arguments']]
        child = subprocess.Popen(command, cwd=d['cwd'], env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(assigned)), stdout=log, stderr=subprocess.STDOUT)
        children.append((child, log, record, assigned))
    errors, completed = [], []
    for child, log, record, assigned in children:
        code = child.wait()
        log.close()
        if code:
            errors.append(dict(library=record['library'], exit_code=code))
        else:
            receipt = ROOT / f"stage3c_space_end_to_end/workflow/score_packs/{record['library']}/COMPLETE.json"
            assert read(receipt)['status'] == 'COMPLETE_B13_FRONT_END_FRESH_SCORER_PACK'
            completed.append(dict(library=record['library'], visible_devices=assigned, result=ref(receipt)))
    assert not errors, errors
    atomic(OUTPUT / 'COMPLETE.json', dict(status='COMPLETE_B13_SPACE_FH_INDEPENDENT_TASK_PACK', time=stamp(), groups=completed,
                                          exact_original_frozen_commands=True, one_training_per_GPU=True,
                                          no_running_task_interrupted=True, preparation=ref(PREPARE)), True)
    print('SPACE_INDEPENDENT_FH_PACK_COMPLETE', len(completed), flush=True)


def dispatch():
    check_code()
    records = read(PREPARE)['held_tasks']
    assert len(records) >= 2
    needs = [need(p['path'], p['status']) for record in records for p in record['descriptor']['requires']]
    gpu = sum(record['descriptor']['resources']['gpu_count'] for record in records)
    assert gpu <= 16
    task = submit('b13_r093_space_independent_FH_pack', Path(__file__).resolve(), ['run'], gpu=gpu, cpu=64, needs=needs, priority=17)
    atomic(ROOT / 'resources/submissions/r093_space_FH_packing.json', dict(time=stamp(), tasks=[task], old_held_tasks=[r['task'] for r in records],
                                                                      exact_same_science=True, disjoint_visible_GPU_slices=True), True)
    print('SPACE_FH_PACK_SUBMITTED', task, gpu, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'dispatch'])
    args = parser.parse_args()
    {'run': run, 'dispatch': dispatch}[args.action]()
