"""Five-minute content/coverage checkpoint of the final CPU merge, read-only."""
from b19_common import *


def main():
    import numpy as np
    root = branch_root('R3_JOINT_SFT')
    output = root / 'acceptance/EARLY_RECOVERED_FULL_MERGE_V1.json'
    assert not output.exists()
    task = 'b19_s2_r3_joint_sft_feedback_full_merge_v1_replacement_attempt1'
    started = Path('/mnt/workspace/compute-pool/pools/main/claims') / task / 'STARTED.json'
    start = read(started)
    age = lambda: (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(start['time'])).total_seconds()
    complete = root / 'feedback/K32/merged/v1/L0/COMPLETE.json'
    while age() < 300 and not complete.exists():
        time.sleep(10)
    folder = root / 'feedback/K32/merged/v1'
    live = read(folder / 'LIVE.json')
    assert live['K'] == 32 and live['total'] == 115434 and 0 < live['done'] <= live['total']
    assert (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(live['time'])).total_seconds() < 300 or complete.exists()
    manifest = read(root / 'resources/FEEDBACK_CASES.json')
    rows = []
    for i in (0, 100, 1000):
        case = manifest['cases'][i]
        packet_path = root / 'feedback/K32/formal/cases' / case['token'] / 'COMPLETE.json'
        packet = read(packet_path)
        assert packet['index'] == case['global_index']
        assert packet['library'] == ref(root / 'library/COMPLETE.json')
        assert ref(packet['arrays']['path']) == packet['arrays']
        with np.load(packet['arrays']['path']) as z:
            assert z['trajectories'].shape == (1, 33, 5, 8, 3)
            assert all(np.isfinite(z[k]).all() for k in z.files)
            assert np.max(abs(z['conditional_own'][0, 0] - case['base_own'])) < 1e-8
            assert z['components'].min() >= -1e-8 and z['components'].max() <= 1 + 1e-8
        rows.append(ref(packet_path))
    save(output, dict(status='PASS_EARLY_FINAL_CPU_MERGE_PROGRESS_AND_COMMITTED_INPUT_CONTENT',
        time=stamp(), task=task, started=ref(started), elapsed_seconds=age(), progress_snapshot=live,
        source_samples=rows, early_finished=complete.exists(),
        unfinished_remote_memmaps_not_assumed_flushed=True,
        final_merged_array_and_full_population_acceptance_still_required=True,
        scientific_source_unchanged=True, validator=ref(Path(__file__))))
    print('B19_R3_EARLY_MERGE_CONTENT_PASS', live['done'], live['total'], flush=True)


if __name__ == '__main__':
    main()
