"""Read-only early content checks on new replacement-node feedback, not old cases."""
from b19_common import *
import argparse
import re

POOL = Path('/mnt/workspace/compute-pool/pools/main')
PAIR = ROOT / 'resources/replacement_nodes_v1'


def main(args):
    import numpy as np
    destination = PAIR / 'first_feedback_content_v1'
    destination.mkdir(exist_ok=True)
    jobs = {x['job'] for x in read(PAIR / 'AUTHORIZATION_V1.json')['nodes']}
    manifests = {}
    print('B19_REPLACEMENT_FIRST_FEEDBACK_CONTENT_WAIT', flush=True)
    while True:
        passed = [j for j in jobs if (destination / (j + '.json')).exists()]
        if len(passed) == len(jobs):
            save(destination / 'COMPLETE.json', dict(
                status='PASS_TWO_REPLACEMENT_NODES_FRESH_FORMAL_FEEDBACK_CONTENT',
                time=stamp(), jobs=sorted(jobs),
                proofs=[ref(destination / (j + '.json')) for j in sorted(jobs)]))
            print('B19_REPLACEMENT_FRESH_FEEDBACK_SCIENTIFIC_PASS_ALL', flush=True)
            return
        for job in jobs - set(passed):
            live_path = POOL / 'nodes' / (job + '-master-0') / 'LIVE.json'
            if not live_path.exists():
                continue
            live = read(live_path)
            assert live['instance_id'] == job
            for task in live.get('tasks', []):
                ident = task['id']
                match = re.fullmatch(r'b19_s2_(r[13]_(?:lora|joint)_sft)_feedback_rest_p(\d+)_v1(?:_replacement_attempt\d+)?', ident)
                if not match:
                    continue
                started_path = POOL / 'claims' / ident / 'STARTED.json'
                start = read(started_path)
                assert start['owner']['instance_id'] == job
                assert start['owner']['session'] == live['session']
                assert len(start['allocation']['devices']) == 16
                begin = datetime.datetime.fromisoformat(start['time']).timestamp()
                age = time.time() - begin
                if age < args.minimum_age_seconds:
                    continue
                branch = match[1].upper()
                root = branch_root(branch)
                if branch not in manifests:
                    manifest = read(root / 'resources/FEEDBACK_CASES.json')
                    teachers = set(manifest['teacher32'])
                    manifests[branch] = (manifest, [i for i in range(115434) if i not in teachers])
                manifest, rest = manifests[branch]
                offset = int(match[2]) * 64
                library_path = root / 'library/COMPLETE.json'
                library = read(library_path)
                delta = np.load(library['artifact']['path'])['delta']
                baseline_roots = read(root / 'base/BASELINE.json')['populations']
                rows, checked_devices = [], set()
                for rank in range(offset, offset + 64):
                    physical = (rank - offset) % 16
                    if physical in checked_devices:
                        continue
                    for position in range(rank, len(rest), 768):
                        case = manifest['cases'][rest[position]]
                        path = root / 'feedback/K32/formal/cases' / case['token'] / 'COMPLETE.json'
                        if not path.exists() or path.stat().st_mtime < begin:
                            continue
                        packet = read(path)
                        if datetime.datetime.fromisoformat(packet['time']).timestamp() < begin:
                            continue
                        assert packet['library'] == ref(library_path)
                        assert packet['index'] == case['global_index'] and not packet['teacher32']
                        assert ref(packet['arrays']['path']) == packet['arrays']
                        source = Path(baseline_roots[case['population']]['root']) / 'generation/cases' / case['token'] / 'COMPLETE.json'
                        base = np.asarray(np.load(read(source)['array']['path']), np.float32)
                        with np.load(packet['arrays']['path']) as z:
                            assert z['trajectories'].shape == (1, 33, 5, 8, 3)
                            assert all(np.isfinite(z[k]).all() for k in z.files)
                            assert np.array_equal(z['trajectories'][0, 0], base)
                            assert np.array_equal(z['delta'][0], delta)
                            assert np.max(abs(z['conditional_own'][0, 0] - case['base_own'])) < 1e-8
                            assert z['components'].min() >= -1e-8 and z['components'].max() <= 1 + 1e-8
                        rows.append(dict(rank=rank, physical_device=physical, completion=ref(path),
                            committed_time=packet['time'], baseline=ref(source)))
                        checked_devices.add(physical)
                        break
                if len(checked_devices) == 16:
                    launches = root / 'feedback/K32/formal/launches' / ident
                    logs = sorted(launches.glob('rank*.log'))
                    assert len(logs) == 64
                    for path in logs:
                        with path.open('rb') as stream:
                            stream.seek(max(0, path.stat().st_size - 8192))
                            assert b'Traceback (most recent call last)' not in stream.read(), str(path)
                    save(destination / (job + '.json'), dict(
                        status='PASS_NEW_NODE_FRESH_FORMAL_FEEDBACK_ON_ALL_16_DEVICE_ASSIGNMENTS',
                        time=stamp(), job=job, task=ident, branch=branch, elapsed_seconds=age,
                        started=ref(started_path), rows=rows, actual_64_rank_logs=len(logs),
                        scope='Fresh commits after this task STARTED; earlier preserved cases excluded.',
                        native_S0_parity='The unchanged frozen worker asserts <2e-4 before each fresh commit; baseline arrays independently checked here.',
                        new_smoke_not_claimed=True, final_full_population_acceptance_still_required=True))
                    print('B19_REPLACEMENT_FRESH_FEEDBACK_SCIENTIFIC_PASS ' + job, flush=True)
                    break
        save(destination / 'LIVE.json', dict(status='ACTIVE_REPLACEMENT_FRESH_FEEDBACK_CONTENT_WAIT',
            time=stamp(), pid=os.getpid(), passed=passed), replace=True)
        time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--minimum-age-seconds', type=int, default=300)
    main(parser.parse_args())
