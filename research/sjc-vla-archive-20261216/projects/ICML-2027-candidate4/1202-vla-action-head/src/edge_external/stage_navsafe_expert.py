"""Register a dedicated native G2 expert without elevating supplementary teacher controls."""

from datetime import datetime, timezone

from interleave_campaigns import NAV_SRC, RUNTIME, TASK
from navsafe_expert_comparison import BODY, EXPERT_NAMES, LOCAL, TARGET
from navsafe_runner import ROOT, actions, read, sha, write
from prioritize_navsafe import READY as NAV_PRIORITY
from promote_navsafe_balanced import task_file
from submit_campaign import BASELINE, DLC, HERE, SECOND_DLC, submit


TOKEN = '0027991369e05ab2'
SMOKE = ROOT / 'dsw-expert-matched-v1'
PROOF = ROOT / 'expert-matched-dsw-proof.json'
STAGE = RUNTIME / 'navsafe-expert-matched-campaign.json'


def accept():
    native_smoke = read(SMOKE / 'accepted.json')
    if (native_smoke['mode'], native_smoke['arms'], native_smoke['scenes'], native_smoke['freeze_sha256']) != (
            'engineering', ['expert'], [TOKEN], sha(ROOT / 'freeze.json')):
        raise ValueError('Expected the real one-card native expert rollout from the original NavSafe bridge')
    path = SMOKE / 'episodes' / TOKEN / 'expert' / 'accepted.json'
    episode = read(path)
    native = actions(path.parent / episode['run'].rsplit('/', 1)[-1], True)
    if native != episode['observed']:
        raise ValueError('The actual expert plan in the native evaluator changed')
    references = [LOCAL / 'dsw-v2/episodes' / TOKEN / arm / 'accepted.json' for arm in ('behavior-pull-e80-r400', 'hard-behavior')]
    references += [ROOT / 'dsw-v1/episodes' / TOKEN / arm / 'accepted.json' for arm in BASELINE]
    if any(read(reference)['observed']['first'] != native['first'] for reference in references):
        raise ValueError('Native expert and local or original policies do not have identical pre-control observations')
    write(PROOF, {'status': 'NAVSAFE_ONE_CARD_NATIVE_EXPERT_INPUTS_MATCH', 'token': TOKEN, 'seed': 0,
                  'actual_expert_decisions': native['decisions'], 'raw_episode_sha256': sha(path),
                  'scope': 'single sampled frozen G2 native plan, 2 Hz waypoints over the same 4 seconds',
                  'first_frames': [row['frame'] for row in native['first']], 'native_trace_sha256': native['trace_sha256'],
                  'matched_reference_sha256': {str(reference): sha(reference) for reference in references},
                  'navsafe_freeze_sha256': sha(ROOT / 'freeze.json')})


def main():
    accept()
    if STAGE.exists():
        return
    active = read(NAV_PRIORITY)['tasks']
    local_aggregate, = [ident for ident in active if '-lc-navsafe-aggregate-' in ident]
    schedule = ROOT / 'balanced-schedule.json'
    frozen = read(ROOT / 'freeze.json')
    groups = read(schedule)['layouts']['4']['shards']
    cases = [*frozen['gate_tokens'], *(case for group in groups for case in group)]
    if len(cases) != 280 or len(set(cases)) != 280:
        raise ValueError('Reproduce the same full 280-scene NavSafe cohort for the expert')
    accepted = {}

    def put(name, command, codes, priority, job, *, gpus=16, needs=(), inputs=()):
        ident = 'c4-e4-navsafe-' + name
        if task_file(ident).exists():
            existing = read(task_file(ident))
            if (existing['after'] != list(needs) or existing['priority'] != priority or existing['resources']['gpus'] != gpus
                    or str(STAGE) not in existing['required_paths'] or sha(task_file(ident)) != sha(TASK / 'records/edge-cluster/tasks' / f'{ident}.json')):
                raise ValueError(f'Unexpected existing expert definition: {ident}')
        else:
            submit(ident, command, [HERE / source for source in codes], gpus=gpus, priority=priority, job=job, deps=needs,
                   gates=[STAGE, PROOF, *inputs])
        accepted[ident] = {'priority': priority, 'job': job, 'sha256': sha(task_file(ident)), 'after': needs}
        return ident

    command = ['{python}', '-B', 'src/edge_external/navsafe_runner.py']
    gate_name, *shard_names = EXPERT_NAMES
    gate = put(gate_name, [*command, 'gate', gate_name, '--arms', 'expert'], NAV_SRC, -17, SECOND_DLC,
               inputs=[ROOT / 'freeze.json'])
    results = [gate]
    for index, name in enumerate(shard_names):
        secondary = index < 2
        job, priority = (SECOND_DLC, -16) if secondary else (DLC, -15)
        results.append(put(name, ['{python}', '-B', 'src/edge_external/navsafe_balanced.py', 'launch', name,
                           '--shard', index, '--shards', 4, '--arms', 'expert'], NAV_SRC, priority, job,
                           needs=[gate], inputs=[ROOT / gate_name / 'accepted.json', schedule]))
    aggregate = put('expert-matched-aggregate-v1', [*command, 'aggregate', BODY.name, '--arms', 'expert', '--batches', *EXPERT_NAMES],
                    NAV_SRC, -16, SECOND_DLC, gpus=0, needs=results)
    put('expert-local-comparison-v1', ['{python}', '-B', 'src/edge_external/navsafe_expert_comparison.py'],
        (*NAV_SRC, 'navsafe_expert_comparison.py', 'local_c4_entry.py', 'actor_extension.py'), -16, SECOND_DLC,
        gpus=0, needs=[aggregate, local_aggregate], inputs=[BODY / 'complete.json', LOCAL / 'paired-aggregate-v1/complete.json'])
    write(STAGE, {'registered_utc': datetime.now(timezone.utc).isoformat(), 'native_actor': 'expert', 'expected_scenes': len(cases),
                  'scene_schedule_sha256': sha(schedule), 'one_card_native_proof_sha256': sha(PROOF),
                  'same_camera_physics_freeze_sha256': sha(ROOT / 'freeze.json'), 'outputs': str(TARGET), 'tasks': accepted})
    print(STAGE)


if __name__ == '__main__':
    main()
