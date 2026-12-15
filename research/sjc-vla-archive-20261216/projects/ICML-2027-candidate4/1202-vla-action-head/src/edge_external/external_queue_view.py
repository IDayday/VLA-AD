"""Present the relevant live public-queue records to the public watch command."""

import argparse
from pathlib import Path

from interleave_campaigns import ALPA_AGG, ALPA_GATE, ALPA_RPC, DOUBLE, NAV_AGG, NAV_GATE, RELEASE
from policy import RUNTIME, read
from promote_navsafe_balanced import POOL
from submit_campaign import DLC, SECOND_DLC


FINAL_RPC = 'c4-e4-alpa-paired-final-rpc-v3'
RECOVERY = 'c4-e4-alpa-two-lane-gate-port-retry-v4'
RECOVERY_PROMOTION = RELEASE.parents[1] / 'edge-external-alpa-recovery-promotion-v4/receipt.json'
NAVSAFE_PROMOTION = RUNTIME / 'navsafe-two-lane-promotion.json'
NAVSAFE_RESUME = RUNTIME / 'navsafe-shard-resume-v1.json'
NAVSAFE_EXPERT_TAIL = RUNTIME / 'navsafe-expert-tail-recovery-v1.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope', choices=('nav-gate', 'alpa-physical-lanes', 'alpa-recovery-lanes', 'alpa-port-retry', 'primary', 'primary-recovered',
                                         'local-consensus', 'local-consensus-priority', 'first-alpa-shards', 'first-nav-shards',
                                         'primary-current', 'local-current', 'expert-current', 'local-nav-gate', 'expert-nav-gate',
                                         'local-transfer-current', 'navsafe-physical-lanes', 'navsafe-rollout-promotion', 'navsafe-recovered-lanes',
                                         'navsafe-native-comparisons', 'navsafe-original-next', 'navsafe-original-full', 'navsafe-local-next',
                                         'navsafe-local-b01', 'navsafe-local-a02', 'navsafe-local-a03', 'navsafe-local-full', 'alpa-renewed-first',
                                         'ungated-navsafe', 'ungated-alpasim', 'ungated-navsafe-gate', 'ungated-alpasim-gate',
                                         'ungated-navsafe-first-a', 'ungated-navsafe-first-b', 'ungated-navsafe-next-b',
                                         'gtrs-source', 'gtrs-navsafe', 'clearance-source', 'gtrs-release-b',
                                         'stage-b-navsafe', 'stage-b-navsafe-gate', 'gtrs-adaptive-source',
                                         'gtrs-ab-eligibility', 'gtrs-final-navsafe', 'gtrs-final-navsafe-gate',
                                         'stage-b-first-production', 'bc-proposal-ensemble', 'gtrs-actual-action-learning', 'gtrs-action-source-followup', 'gtrs-dac-tie-navtest', 'gtrs-matched-drivor-a20', 'gtrs-final-first-production', 'bc-final-navsafe', 'bc-final-navsafe-recovered', 'gtrs-cross-node-gate', 'bc-final-navsafe-gate', 'bc-g2-teacher-continuation', 'bc-g2-teacher-continuation-exact', 'bc-g2-teacher-continuation-v2-eligibility', 'bc-g2-teacher-continuation-waymo', 'bc-g2-source-confirm-capture', 'gtrs-native-teacher-navsafe-fixed16', 'causal-interpolation-source', 'matched-executed-readout', 'matched-executed-source-native', 'executed-intensity', 'ensemble-exact-cpu', 'executed-cross', 'executed-strength-exact', 'ensemble-final-navsafe', 'ensemble-final-navsafe-gate', 'ensemble-final-wod-exact', 'offset-native-source-labels', 'offset-native-drivor-release', 'ensemble-final-navsafe-first', 'offset-expansion-early', 'offset-expansion-full', 'offset-expansion-matched-full', 'offset-recorded-recovery-fourth', 'offset-recorded-recovery-fourth-early', 'six-final-a-navsafe-gate', 'six-final-a-navsafe',
                                         'human-final-a-hug', 'human-final-a-gate', 'human-final-a-finish', 'human-reactive-value',
                                         'human-hard-b-gate', 'human-hard-b-finish', 'human-issued-ensemble', 'human-a-narrow-v1',
                                         'human-a-narrow-prior-hug', 'human-a-narrow-waymo', 'human-a-narrow-full', 'hug-scene-0010'))
    args = parser.parse_args()
    retired_tasks = []
    if args.scope == 'human-a-narrow-prior-hug':
        selected = ['c4-e4-human-a-v1-closure-conditional', 'c4-e4-human-endpoint-b-hug436']
    elif args.scope == 'hug-scene-0010':
        selected = list(read(RUNTIME/'hug-scene-0010/queue.json')['jobs'])
    elif args.scope == 'human-a-narrow-waymo':
        selected = ['c4-e4-human-a-narrow-waymo-native']
    elif args.scope == 'human-a-narrow-full':
        selected = ['c4-e4-human-a-narrow-hug436', 'c4-e4-human-a-narrow-report']
    elif args.scope == 'human-a-narrow-v1':
        home = RUNTIME/'human-a-narrow-margin'
        if (home/'queue-slack.json').is_file():
            compact = read(home/'queue-slack.json')
            selected = compact['tasks']
            retired_tasks = [compact['retained_original']]
        else:
            selected = list(read(home/'queued.json')['tasks'])
    elif args.scope == 'human-issued-ensemble':
        selected = list(read(RUNTIME/'offset-native-IDM/human-issued-ensemble-weights/queued.json')['tasks'])
    elif args.scope == 'human-hard-b-gate':
        selected = ['c4-e4-navsafe-human-hard-b-gate-v1']
    elif args.scope == 'human-hard-b-finish':
        selected = list(read(RUNTIME/'navsafe/human-hard-b/queue.json')['tasks'])
    elif args.scope == 'human-reactive-value':
        selected = list(read(RUNTIME/'offset-native-IDM/human-reactive-value/queued.json')['tasks'])
    elif args.scope == 'human-final-a-hug':
        selected = ['c4-e4-human-shared-anchor-transfer-hug436']
    elif args.scope == 'human-final-a-gate':
        selected = ['c4-e4-navsafe-human-final-a-gate-v1']
    elif args.scope == 'human-final-a-finish':
        selected = list(read(RUNTIME/'navsafe/human-final-a/queue.json')['tasks'])
    elif args.scope == 'six-final-a-navsafe-gate':
        selected=['c4-e4-navsafe-six-final-a-gate-v1']
    elif args.scope == 'six-final-a-navsafe':
        home = RUNTIME/'navsafe/six-final-a'
        selected = list(read(home/'queue.json')['tasks'])
        hold = home/'held-for-same-GT-reference.json'
        if hold.is_file():
            retired_tasks = list(read(hold)['unclaimed_task_archive'])
            selected = [name for name in selected if name not in retired_tasks]
    elif args.scope == 'offset-recorded-recovery-fourth-early':
        selected=list(read(RUNTIME/'offset-native-IDM/expanded/early-recovery-fourth-queue.json')['tasks'])
    elif args.scope == 'offset-recorded-recovery-fourth':
        selected=list(read(RUNTIME/'offset-native-IDM/recorded-recovery-fourth/queued.json')['tasks'])
    elif args.scope == 'offset-expansion-matched-full':
        selected=list(read(RUNTIME/'offset-native-IDM/expanded/queue-with-full-matched-control.json')['tasks'])
    elif args.scope in ('offset-expansion-early','offset-expansion-full'):
        root=RUNTIME/'offset-native-IDM/expanded'
        queue=root/'queue-active-source-index-v2.json'
        selected=list(read(queue if queue.is_file() else root/'queued.json')['tasks'])
        if args.scope.endswith('-early'):
            selected=[n for n in selected if '-tail-' not in n and not n.endswith('full-true')]
    elif args.scope == 'offset-native-drivor-release':
        selected = [f'c4-e4-offset-drivor-release-{key}' for key in ('reactive','v1','summary')]
    elif args.scope == 'offset-native-source-labels':
        selected = ['c4-e4-offset-native-'+label for label in ('fit-export','design-export','fit-score','design-score','summary')]
    elif args.scope == 'ensemble-final-navsafe-first':
        selected = ['c4-e4-navsafe-ensemble-final-b-pooled-00-01-v1']
    elif args.scope in ('ensemble-final-navsafe','ensemble-final-navsafe-gate'):
        selected = ['c4-e4-navsafe-ensemble-final-b-gate-v1'] if args.scope.endswith('-gate') else list(
            read(RUNTIME/'navsafe/ensemble-final-b/queue.json')['tasks'])
    elif args.scope == 'ensemble-final-wod-exact':
        selected = ['c4-e4-ensemble-final-wod-exact-v4','c4-e4-ensemble-final-wod-factorial']
    elif args.scope == 'executed-strength-exact':
        selected = [f'c4-e4-executed-strength-exact-{mode}' for mode in ('export','v1','v2','report')]
    elif args.scope == 'executed-cross':
        selected = [f'c4-e4-executed-cross-{mode}' for mode in ('source','export','v1','v2','waymo','report')]
    elif args.scope == 'ensemble-exact-cpu':
        selected = [f'c4-e4-ensemble-exact-{mode}' for mode in ('export','v1','v2','report')]
    elif args.scope == 'executed-intensity':
        selected = [f'c4-e4-executed-intensity-{mode}' for mode in ('source','export','v1','v2','waymo','report')]
    elif args.scope == 'matched-executed-source-native':
        selected = ['c4-e4-executed-readout-source-v1-intersection','c4-e4-executed-readout-summary-v2']
    elif args.scope == 'matched-executed-readout':
        selected = [f'c4-e4-executed-readout-{stage}' for stage in
                    ('menu','train','export','v1','v2','waymo','source','source-v1','summary')]
    elif args.scope == 'causal-interpolation-source':
        selected = ['c4-e4-causal-interpolation-held-source-audit', 'c4-e4-causal-interpolation-held-source-fit']
    elif args.scope == 'gtrs-native-teacher-navsafe-fixed16':
        selected = list(read(RUNTIME/'navsafe/official-gtrs-teacher/registered.json')['tasks'])
    elif args.scope == 'bc-g2-source-confirm-capture':
        selected = ['c4-e4-source-recovery-confirm-replay', 'c4-e4-bc-g2-held-source-response-confirm']
        interpolation_confirmation = 'c4-e4-causal-interpolation-independent-confirm'
        if (POOL/'tasks'/f'{interpolation_confirmation}.json').exists():
            selected.append(interpolation_confirmation)
    elif args.scope.startswith('bc-g2-teacher-continuation'):
        selected = read(RUNTIME/'bc-g2-teacher-continuation/queue.json')['tasks']
        if args.scope.endswith('eligibility'):
            selected = [key for key in selected if key.endswith('-v2-cpu-v2')]
        elif args.scope.endswith('waymo'):
            selected = [key for key in selected if key.endswith('-waymo-native-env-v3')]
    elif args.scope == 'gtrs-cross-node-gate':
        selected = ['c4-e4-navsafe-gtrs-cross-node-16-prefix-v1']
    elif args.scope == 'bc-final-navsafe-gate':
        selected = ['c4-e4-navsafe-bc-final-b-gate-v1', 'c4-e4-navsafe-bc-final-b-matched-gate-v1']
    elif args.scope in ('bc-final-navsafe', 'bc-final-navsafe-recovered'):
        selected = list(read(RUNTIME / 'navsafe/bc-final-b/queue.json')['tasks'])
    elif args.scope == 'gtrs-final-first-production':
        selected = ['c4-e4-navsafe-gtrs-final-eligible-balanced-00-v1']
    elif args.scope == 'gtrs-matched-drivor-a20':
        selected = ['c4-e4-gtrs-matched-drivor-a20-native-navtest']
    elif args.scope == 'gtrs-dac-tie-navtest':
        selected = ['c4-e4-gtrs-dac-tie-native-navtest-v1v2']
    elif args.scope == 'gtrs-action-source-followup':
        selected = ['c4-e4-gtrs-dac-tie-native-navtest-v1v2', 'c4-e4-gtrs-actual-action-source-joint-labels-v1',
                    'c4-e4-gtrs-actual-action-w4s-matched-two-by-two-v1']
    elif args.scope == 'gtrs-actual-action-learning':
        selected = ['c4-e4-gtrs-actual-action-source-labels-v2', 'c4-e4-gtrs-actual-action-source-learning-v2']
    elif args.scope == 'nav-gate':
        selected = [NAV_GATE]
    elif args.scope == 'alpa-physical-lanes':
        selected = [ALPA_GATE, ALPA_RPC, DOUBLE]
    elif args.scope == 'alpa-recovery-lanes':
        selected = [ALPA_GATE, ALPA_RPC, 'c4-e4-alpa-two-lane-gate-recovery-v3']
    elif args.scope == 'alpa-port-retry':
        selected = [ALPA_GATE, ALPA_RPC, RECOVERY]
    elif args.scope == 'local-consensus':
        selected = list(read(RUNTIME / 'local-consensus-campaign.json')['tasks'])
    elif args.scope == 'local-consensus-priority':
        selected = list(read(RUNTIME / 'local-consensus-priority.json')['tasks'])
    elif args.scope == 'first-alpa-shards':
        selected = [f'c4-e4-alpa-{kind}-interleave-{i:02}-v3' for i in (0, 1) for kind in ('paired', 'rpc')]
    elif args.scope == 'first-nav-shards':
        selected = [f'c4-e4-navsafe-paired-interleave-{i:02}-v3' for i in (0, 2)]
    elif args.scope == 'local-current':
        selected = [ident for ident in read(RUNTIME / 'local-consensus-priority.json')['tasks'] if '-lc-alpa-' in ident]
        selected += [ident for ident in read(RUNTIME / 'navsafe-priority.json')['tasks'] if '-lc-navsafe-' in ident]
    elif args.scope == 'local-transfer-current':
        selected = ['c4-e4-lc-alpa-gate-v1-p12', 'c4-e4-lc-alpa-gate-rpc-v1-p12']
        selected += list(read(RUNTIME / 'local-alpasim-lanes.json')['tasks'])
        selected += [ident for ident in read(RUNTIME / 'navsafe-priority.json')['tasks'] if '-lc-navsafe-' in ident]
    elif args.scope == 'expert-current':
        selected = list(read(RUNTIME / 'navsafe-expert-matched-campaign.json')['tasks'])
    elif args.scope == 'local-nav-gate':
        selected = [ident for ident in read(RUNTIME / 'navsafe-priority.json')['tasks'] if '-lc-navsafe-gate-' in ident]
    elif args.scope == 'expert-nav-gate':
        selected = ['c4-e4-navsafe-expert-matched-gate-v1']
    elif args.scope == 'navsafe-physical-lanes':
        selected = ['c4-e4-navsafe-two-lane-physical-v1']
    elif args.scope == 'navsafe-rollout-promotion':
        selected = ['c4-e4-navsafe-two-lane-promote-v1']
    elif args.scope == 'navsafe-recovered-lanes':
        selected = ['c4-e4-navsafe-two-lane-physical-reuse-v2', 'c4-e4-navsafe-two-lane-promote-reuse-v2']
    elif args.scope == 'navsafe-native-comparisons':
        selected = ['c4-e4-navsafe-hard-original64-expert-full-v1']
    elif args.scope == 'navsafe-original-next':
        selected = ['c4-e4-navsafe-paired-interleave-03-v3-navprio']
    elif args.scope == 'navsafe-original-full':
        selected = [NAV_AGG]
    elif args.scope == 'navsafe-local-next':
        selected = ['c4-e4-lc-navsafe-balanced-shard-00-v1-navprio']
    elif args.scope == 'navsafe-local-b01':
        selected = ['c4-e4-lc-navsafe-balanced-shard-01-v1-navprio']
    elif args.scope in ('navsafe-local-a02', 'navsafe-local-a03'):
        selected = [f'c4-e4-lc-navsafe-balanced-shard-{args.scope[-2:]}-v1-navprio']
    elif args.scope == 'navsafe-local-full':
        selected = ['c4-e4-lc-navsafe-aggregate-v1-navprio']
    elif args.scope == 'alpa-renewed-first':
        selected = ['c4-e4-alpa-paired-interleave-04-v4', 'c4-e4-alpa-rpc-interleave-04-v3']
    elif args.scope == 'gtrs-source':
        selected = ['c4-e4-gtrs-three-students-source-train-v1', 'c4-e4-gtrs-three-students-navtest-v2-v1']
    elif args.scope == 'gtrs-adaptive-source':
        selected = ['c4-e4-gtrs-three-readouts-navtest-v2-v2']
    elif args.scope == 'gtrs-ab-eligibility':
        selected = ['c4-e4-gtrs-three-students-navtest-v1-v1','c4-e4-gtrs-three-readouts-navtest-v1-v1',
                    'c4-e4-gtrs-navtest-ab-eligibility-v1']
    elif args.scope.startswith('gtrs-final-navsafe'):
        selected = list(read(RUNTIME/'navsafe/gtrs-final-eligible/queue.json')['tasks'])
        if args.scope.endswith('-gate'):
            selected = [x for x in selected if '-gate-' in x]
    elif args.scope == 'bc-proposal-ensemble':
        selected = ['c4-e4-bc-proposal-ensemble-navtest-v1v2','c4-e4-bc-proposal-ensemble-wod-v1']
    elif args.scope == 'gtrs-navsafe':
        selected = list(read(RUNTIME / 'gtrs-teacher/matched-students/navsafe-queue.json')['tasks'])
    elif args.scope == 'clearance-source':
        selected = ['c4-e4-source-road-clearance-composed-navtest-v2-v1']
    elif args.scope == 'gtrs-release-b':
        selected = ['c4-e4-heading-winner-full-post-primary-p12']
    elif args.scope.startswith('stage-b-navsafe'):
        home = RUNTIME / 'navsafe/registered-transfer/target-v2-e80-a50'
        selected = list(read(home / 'queue.json')['tasks'])
        if args.scope.endswith('-gate'):
            selected = [x for x in selected if '-gate-' in x]
    elif args.scope == 'stage-b-first-production':
        selected = ['c4-e4-navsafe-stage-b-v2-e80-a50-balanced-00-v1']
    elif args.scope.startswith('ungated-'):
        domain = args.scope.split('-')[1]
        selected = list(read(RUNTIME/'ungated-campaign.json')['domains'][domain]['tasks'])
        if args.scope.endswith('-gate'):
            selected = [ident for ident in selected if '-gate-' in ident]
        elif '-first-' in args.scope:
            shard = 2 if args.scope.endswith('-a') else 0
            selected = [ident for ident in selected if f'-shard-{shard:02}-' in ident]
        elif args.scope == 'ungated-navsafe-next-b':
            selected = [ident for ident in selected if '-shard-01-' in ident]
    else:
        cases = list(read(RELEASE)['production'])
        if args.scope in ('primary-recovered', 'primary-current'):
            recovered = read(RECOVERY_PROMOTION)
            cases = [ident for ident in cases if '-navsafe-' in ident] + list(recovered['active_gpu_tasks'].values())
        if args.scope == 'primary-current':
            changes = {row['old']: ident for ident, row in read(RUNTIME / 'navsafe-priority.json')['tasks'].items()}
            cases = [changes.get(ident, ident) for ident in cases]
        selected = [ALPA_GATE, ALPA_RPC, NAV_GATE, ALPA_AGG, NAV_AGG, FINAL_RPC, *cases,
                    *(f'c4-e4-alpa-rpc-interleave-{i:02}-v3' for i in range(16))]
    root = RUNTIME / 'public-queue-views' / args.scope
    for folder in ('events', 'tasks', 'claims', 'results', 'invalid', 'nodes', 'bindings'):
        (root / folder).mkdir(parents=True, exist_ok=True)
    for ident in retired_tasks:
        for relative in (f'tasks/{ident}.json', f'claims/{ident}', f'results/{ident}.json', f'invalid/{ident}.json'):
            stale = root / relative
            if stale.is_symlink() and stale.readlink() == POOL / relative:
                stale.unlink()

    replacements = {}
    for receipt in (NAVSAFE_RESUME, NAVSAFE_PROMOTION, NAVSAFE_EXPERT_TAIL):
        if receipt.is_file():
            replacements.update(read(receipt)['replacements'])
    if replacements:
        for original in set(selected).intersection(replacements):
            for folder, name in (('tasks', original + '.json'), ('claims', original),
                                 ('results', original + '.json'), ('invalid', original + '.json')):
                relative = Path(folder) / name
                retired = root / relative
                if retired.is_symlink() and retired.readlink() == POOL / relative:
                    retired.unlink()
        selected = [replacements.get(ident, ident) for ident in selected]

    def link(relative):
        source, target = POOL / relative, root / relative
        if target.is_symlink():
            if target.readlink() != source:
                raise ValueError(f'Unexpected existing watch source: {target}')
        else:
            target.symlink_to(source)

    link('POOL.json')
    for task in selected:
        for folder, name in (('tasks', task + '.json'), ('claims', task), ('results', task + '.json'), ('invalid', task + '.json')):
            link(f'{folder}/{name}')
    # Dependencies remain independently observable even when excluded from the displayed subset.
    for task in (read(POOL / 'tasks' / (ident + '.json')) for ident in selected):
        for dependency in task['after']:
            link(f'results/{dependency}.json')
    for node in (DLC + '-master-0', SECOND_DLC + '-master-0'):
        link(f'nodes/{node}')
        link(f'bindings/{node}.json')
    print(root)


if __name__ == '__main__':
    main()
