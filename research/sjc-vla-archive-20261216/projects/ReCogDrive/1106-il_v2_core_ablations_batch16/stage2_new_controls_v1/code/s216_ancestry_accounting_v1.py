"""Describe weighted source groups without claiming independent observations."""
from s215_common_v1 import *
from collections import defaultdict


def main():
    extra = ROOT / 'S216_targeted_build'
    eligibility = extra / 'ELIGIBILITY_V2.json'
    pool = [r for r in read(eligibility)['records'] if r['legal_TRAIN_ancestry']]
    pairs = extra / 'library_fit_v1/PAIRS.json'
    data = read(pairs)
    synthetic = [r for r in data['rows'] if r['domain'] == 'enterprise']
    weights = defaultdict(float)
    for row in synthetic: weights[row['ancestry_group']] += row['fit_weight']
    assert len(synthetic) == data['synthetic_pairs'] == 203
    assert len(weights) == data['synthetic_independent_ancestor_pairs'] == 185
    assert all(abs(w - 1.) < 1e-12 for w in weights.values())
    def counts(rows):
        return dict(rows=len(rows), distinct_A=len({r['source_A'] for r in rows}),
                    distinct_B=len({r['target_B'] for r in rows}),
                    distinct_A_B_combinations=len({r['ancestry_group'] for r in rows}))
    save(extra / 'ANCESTRY_ACCOUNTING_V1.json', dict(
        status='PASS_S216_SOURCE_GROUP_AND_EFFECTIVE_FIT_WEIGHT_ACCOUNTING',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        eligible_pool=counts(pool), qualified_pairs=counts(synthetic),
        real_pairs=data['real_pairs'], synthetic_total_fit_weight=sum(weights.values()),
        synthetic_fit_weight_fraction=sum(weights.values()) / (data['real_pairs'] + sum(weights.values())),
        same_A_B_qualified_variant_weights_sum_one=True,
        unique_source_combinations_not_independent_statistical_samples=True,
        legacy_independent_ancestor_field_means_distinct_composite_keys_only=True,
        no_library_or_training_or_selection_changed=True,
        sources=[ref(eligibility), ref(pairs)]))
    print('S216_SOURCE_GROUP_ACCOUNTING_VERIFIED_NO_INDEPENDENCE_CLAIM', flush=True)


if __name__ == '__main__': main()
