"""Formal RL exposure-weighted signal statistics through an atomic checkpoint.

Only training logs are read. Upstream logprob derivatives are not presented as
net parameter gradients, and append-only traces are referenced by byte-prefix SHA.
"""
from b22_common_v1 import *
import argparse, collections, csv, math

FIELDS = ['reward_mean','reward_SD_mean','zero_variance_group_fraction',
    'nonzero_advantage_group_fraction','actual_policy_logprob_gradient_group_fraction',
    'actual_policy_logprob_gradient_candidate_fraction','policy_loss','reference_BC_loss']


def analyze(group):
    import numpy as np
    run = ROOT/'runs'/group/'FORMAL_V1/formal'
    cfg = read(ROOT/'configs'/group/'FORMAL_V1.json')
    assert cfg['kind'] == 'GRPO' and not cfg['search_only']
    checkpoints = [read(p) for p in (run/'checkpoints').glob('*.json')]
    checkpoint = max(checkpoints,key=lambda r:r['completed_updates'])
    cutoff = checkpoint['completed_updates']
    values = collections.defaultdict(lambda:{k:[] for k in FIELDS})
    updates = collections.defaultdict(set)
    seen = set()
    padded = retries = 0
    sources = []
    for folder in sorted((run/'attempts').glob('*')):
        if not (folder/'INITIALIZATION.json').exists():
            continue
        init = read(folder/'INITIALIZATION.json')
        assert init['config'] == cfg and init['world'] == 16
        for rank in range(16):
            path = folder/f'rank{rank:02d}_UPDATES.jsonl'
            if not path.exists():
                continue
            digest = hashlib.sha256()
            consumed = count = 0
            with path.open('rb') as stream:
                for raw in stream:
                    if not raw.endswith(b'\n'):
                        break
                    row = json.loads(raw)
                    u = row['update']
                    if u > cutoff:
                        break
                    assert (rank,u) not in seen, 'overlapping_replayed_trace_requires_explicit_chain_review'
                    seen.add((rank,u))
                    digest.update(raw)
                    consumed += len(raw)
                    count += 1
                    assert math.isfinite(row['gradient'])
                    retries += row['AMP_retries']
                    epoch = (u-1)//cfg['updates_per_epoch']+1
                    updates[epoch].add(u)
                    for item in row['details']:
                        if not item['valid']:
                            padded += 1
                            continue
                        assert item['policy_hook_excludes_reference_branch']
                        assert item['hook_is_upstream_logprob_gradient_not_net_parameter_gradient']
                        for key in FIELDS:
                            v = item[key]
                            assert math.isfinite(v)
                            if key.endswith('fraction'):
                                assert 0 <= v <= 1
                            values[epoch][key].append(v)
            if count:
                sources.append(dict(path=str(path.resolve()),bytes_prefix=consumed,
                    sha256_prefix=digest.hexdigest(),rank=rank,recorded_updates=count,
                    whole_file_may_keep_growing=True))
    assert seen == {(rank,u) for rank in range(16) for u in range(1,cutoff+1)}
    rows = []
    for epoch in sorted(values):
        d = values[epoch]
        size = len(d['reward_mean'])
        assert all(len(v) == size for v in d.values())
        r = dict(epoch=epoch,first_update=min(updates[epoch]),last_update=max(updates[epoch]),
            complete_nominal_epoch=len(updates[epoch]) == cfg['updates_per_epoch'],valid_reward_groups=size)
        r.update({k:float(np.mean(v)) for k,v in d.items()})
        r['reward_SD_q25'],r['reward_SD_median'],r['reward_SD_q75'] = map(float,np.quantile(d['reward_SD_mean'],[.25,.5,.75]))
        rows.append(r)
    total = sum(r['valid_reward_groups'] for r in rows)
    overall = {key:sum(r[key]*r['valid_reward_groups'] for r in rows)/total for key in FIELDS}
    folder = ROOT/'analysis/rl_signal/formal_snapshots'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')/group
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/'BY_EPOCH.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(folder/'COMPLETE.json',dict(status='PASS_FORMAL_RL_SIGNAL_PREFIX_ALL_RANKS',time=stamp(),group=group,
        through_update=cutoff,through_checkpoint=checkpoint,world=16,valid_groups=total,
        padded_groups_excluded=padded,rank_update_AMP_retry_sum=retries,
        overall_exposure_weighted_statistics=overall,by_epoch=rows,sources=sources,
        CSV=ref(folder/'BY_EPOCH.csv'),group_size=8,
        fixed_reference_BC_coefficient=cfg['reference_BC_coefficient'],
        reference_BC_loss_is_native_returned_scalar_no_unverified_rescaling=True,
        train_sampling_exposure_statistics_not_natural_population_performance=True,
        upstream_policy_hook_not_net_parameter_gradient_or_proven_quality_gain=True,
        successful_update_trace_final_attempt_statistics_not_all_retried_rollouts=True,
        no_TUNE_TEST_or_optimizer_update=True,not_a_final_course_claim=cutoff%cfg['updates_per_epoch'] != 0 or not (ROOT/'selection'/group/'FINAL_SELECTION_V1.json').exists()))
    print('FORMAL_RL_SIGNAL_CURVE_PREFIX_ACCEPTED',group,cutoff,total,str(folder),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group',required=True,choices=['B22-GRPO-NAT','B22-GRPO-BAL'])
    analyze(parser.parse_args().group)
