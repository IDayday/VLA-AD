"""Withdraw only unclaimed routine CPU eval metadata; resubmit immutable code."""
from cpt_common_v1 import *
import subprocess


def main():
    pool = Path('/mnt/workspace/compute-pool/pools/main')
    folder = ROOT / 'resources/visual_priority_schedule_v4'
    folder.mkdir(exist_ok=False)
    archive = folder / 'withdrawn_unclaimed_CPU_tasks'; archive.mkdir()
    # The private manager/controller/finish are stopped first. No public worker
    # or in-flight scientific process is stopped or reconfigured.
    stopped = read(folder.parent / 'VISUAL_CPU_PRIORITY_PRIVATE_HANDOVER_V4.json')
    assert stopped['only_exact_private_monitor_PIDs_stopped']
    candidates = []
    for path in sorted((pool / 'tasks').glob('b16_cpt_*.json')):
        t = read(path); ident = t['id']
        if t['group'] != GROUP or t['resources']['gpus'] != 0:
            continue
        if not any(x.endswith('/cpt_evaluate_v1.py') for x in t['argv']):
            continue
        if 'metric' not in t['argv'] and 'merge' not in t['argv']:
            continue
        if t['priority'] >= 40:
            continue
        if (pool / 'claims' / ident).exists() or (pool / 'results' / (ident + '.json')).exists():
            continue
        candidates.append(t)
    ids = {t['id'] for t in candidates}
    # Dependencies from another batch must never be silently rewritten.
    for path in (pool / 'tasks').glob('*.json'):
        t = read(path)
        if ids.intersection(t.get('after', [])):
            assert t['id'] in ids, ('Unaccounted consumer of an unclaimed CPU task', t['id'])
    save(folder / 'BEFORE.json', dict(time=stamp(), ids=sorted(ids), all_scientific_code_unchanged=True))
    for t in candidates:
        ident = t['id']
        assert not (pool / 'claims' / ident).exists() and not (pool / 'results' / (ident + '.json')).exists()
        os.rename(pool / 'tasks' / (ident + '.json'), archive / (ident + '.json'))
    for _ in range(45):
        raced = [i for i in ids if (pool / 'claims' / i).exists() or (pool / 'results' / (i + '.json')).exists()]
        if raced:
            for ident in ids:
                os.rename(archive / (ident + '.json'), pool / 'tasks' / (ident + '.json'))
            save(folder / 'RACE_RESTORED_ALL.json', dict(time=stamp(), raced=raced))
            raise AssertionError('Claim race restored all old task definitions; no duplicate was submitted')
        time.sleep(1)
    aliases = {i: i + '_vis4' for i in ids}
    save(folder / 'CPU_TASK_ALIASES_V1.json', dict(status='WITHDREW_ONLY_UNCLAIMED_CPU_EVALUATIONS_FOR_VISUAL_PRIORITY',
        time=stamp(), aliases=aliases, archived_originals={i: ref(archive / (i + '.json')) for i in ids},
        K23_B21_VIS_priorities_untouched=True, CPU_score_priority=151, CPU_merge_priority=152,
        priority_offsets_preserved=True, scientific_budget_data_code_and_outputs_unchanged=True,
        no_inflight_scientific_process_stopped=True, claim_race_grace_seconds=45))
    submitted = []
    for t in candidates:
        ident = t['id']; new = aliases[ident]
        offset = read(ROOT / 'configs' / (t['argv'][t['argv'].index('--experiment') + 1] + '.json'))['priority']
        priority = (151 if 'metric' in t['argv'] else 152) + offset
        command = ['/mnt/workspace/compute-pool/bin/pool', 'submit', '--id', new, '--group', GROUP,
            '--gpus', '0', '--cpus', str(t['resources']['cpus']), '--mem-gb', str(t['resources']['memory_gb']),
            '--priority', str(priority), '--cwd', t['cwd'].replace('{workspace}', str(W.parent)),
            '--stall-seconds', str(t['stall_seconds'])]
        for dep in t['after']:
            command += ['--after', aliases.get(dep, dep)]
        for need in t['requires_status']:
            command += ['--require-status', need['path'].replace('{workspace}', str(W.parent)) + '=' + need['status']]
        for key, value in t['environment'].items():
            command += ['--env', key + '=' + value]
        for path, digest in t['code_files'].items():
            path = path.replace('{workspace}', str(W.parent))
            assert sha(path) == digest
            command += ['--code', path]
        command += ['--'] + t['argv']
        value = json.loads(subprocess.check_output(command, text=True))
        save(ROOT / 'resources/submissions' / (new + '.json'), dict(id=new, task=value, supersedes=ref(archive / (ident + '.json'))))
        submitted.append(new)
    save(folder / 'COMPLETE.json', dict(status='PASS_CPU_ROUTINE_PRIORITIES_BEHIND_VISUAL_WITH_IMMUTABLE_SCIENCE',
        time=stamp(), submitted=submitted, preserved_inflight=True))
    print('CPT_ROUTINE_CPU_PRIORITY_MIGRATED_WITHOUT_SCIENCE_CHANGE', len(submitted), flush=True)


if __name__ == '__main__':
    main()
