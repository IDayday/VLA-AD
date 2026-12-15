"""Bind the complete official eval875 panel to independently decoded native action responses."""

from pathlib import Path

from alpa_runner import SEED, population, read, sha, write
from interleave_campaigns import ALPA, RELEASE
from submit_campaign import BASELINE


def main():
    final = ALPA / 'paired-aggregate-v1'
    metrics = final / 'complete.json'
    summary = read(metrics)
    pair = final / 'first-and-native.json'
    first = read(pair)
    if (summary['status'] != 'ALPASIM_EVAL875_G2_OFFICIAL_COMPLETE' or summary['scenes'] != 875 or summary['seed'] != SEED
            or summary['trace_and_receipt_sha256'] != sha(pair) or summary['clips_sha256'] != sha(final / 'clips.csv')
            or set(first) != set(population())):
        raise ValueError('Official full eval875 sources do not match the frozen roster and native evaluator results')
    proof_paths = [ALPA / 'paired-gate-v1/native-rpc-proof.json',
                   *(ALPA / f'two-lane-shard-interleave-{i:02}-v3/native-rpc-proof.json' for i in range(16))]
    records, hashes = {}, {}
    for proof_path in proof_paths:
        proof = read(proof_path)
        if proof['status'] != 'NATIVE_RPC_PLANS_VERIFIED' or proof['plan_sha256'] != sha(proof_path.parent / 'plan.json'):
            raise ValueError(f'No signed native response checks for {proof_path.parent}')
        hashes[str(proof_path)] = sha(proof_path)
        for event in proof['records']:
            clip, arm = event['clip'], event['arm']
            session = first[clip]['arms'][arm]
            row = session['row']
            raw = Path(row['rollout_directory']) / 'metrics.parquet'
            if ((clip, arm) in records or arm not in BASELINE or event['session_id'] != row['rollout_uuid']
                    or event['seed'] != SEED or event['first_t0_us'] != first[clip]['first']['t0_us'] or event['submitted_poses'] != 8
                    or event['trace_sha256'] != session['trace_sha256'] or event['official_metrics_sha256'] != sha(raw)):
                raise ValueError(f'Unexpected or modified scored simulator response: {clip}/{arm}')
            records[clip, arm] = event['max_absolute_pose_error']
    expected = {(clip, arm) for clip in first for arm in BASELINE}
    if set(records) != expected:
        raise ValueError('Independent RPC proof must cover 1,750 native scored rollouts')
    write(final / 'native-rpc-proof.json', {'status': 'OFFICIAL_ALPASIM_EVAL875_AND_ALL_NATIVE_RPC_VERIFIED',
                                          'official_metrics_sha256': sha(metrics), 'cases': len(first), 'rollouts': len(records),
                                          'max_absolute_pose_error': max(records.values()), 'seed': SEED,
                                          'native_proof_sha256': hashes, 'scheduling_receipt_sha256': sha(RELEASE)})


if __name__ == '__main__':
    main()
