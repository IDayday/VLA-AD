"""Archive only the never-claimed long tasks for the now historical DrivoR A."""

from pathlib import Path

from gtrs_teacher_source import TASK, digest, read, utc, write
from promote_navsafe_balanced import POOL, SPECS, copy_exact, task_file, unclaimed
from six_final_a_navsafe import APPROVED, BASE, HOME


ARCHIVE = TASK/'records/edge-cluster/edge-external-drivor-a-hold-for-gt'
GATE = BASE+'gate-v1'
SUFFIXES = ('matched-with-b-v1', 'matched-full-v1', 'pooled-02-03-v1', 'pooled-00-01-v1')


def main():
    if APPROVED.exists():
        raise ValueError('The historical DrivoR A long campaign has a live release marker')
    preceding = read(HOME/'queue.json')
    if set(preceding['tasks']) != {GATE, *[BASE+k for k in SUFFIXES]}:
        raise ValueError('Unexpected study member in the old A campaign')
    ids = [BASE+x for x in SUFFIXES]
    if not all(unclaimed(x) for x in ids):
        raise ValueError('A claimed task must retain its original definition')
    for ident in ids:
        expected = preceding['tasks'][ident]
        path = task_file(ident) if task_file(ident).is_file() else ARCHIVE/f'{ident}.json'
        if digest(path) != expected or digest(SPECS/f'{ident}.json') != expected:
            raise ValueError('Archived study must preserve the original signed definition')
        if read(path)['group'] != 'c4-vla1202-edge':
            raise ValueError('Do not touch another pool group')
    gate_path = task_file(GATE)
    if digest(gate_path) != preceding['tasks'][GATE] or unclaimed(GATE):
        raise ValueError('The already-claimed fixed physical gate must remain running')
    protected = [task_file(n) for n in (
        'c4-e4-navsafe-ensemble-final-b-pooled-02-03-v1', 'c4-e4-navsafe-ensemble-final-b-matched-full-v1',
        'c4-e4-navsafe-ensemble-final-b-matched-full-bc-control-v1', 'c4-e4-hug-common-node-hard-full',
        'c4-e4-hug-common-node-four-runs')]
    originals = {str(p): digest(p) for p in protected}
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    gate_owner = POOL/'claims'/GATE/'OWNER.json'
    if gate_owner.is_file():
        copy_exact(gate_owner, ARCHIVE/'fixed16-owner.json')
    receipts = {}
    for ident in ids:
        live = task_file(ident)
        held = ARCHIVE/f'{ident}.json'
        if live.is_file():
            if not unclaimed(ident) or APPROVED.exists():
                raise ValueError('Long DrivoR A tasks may not be claimed during this archive')
            copy_exact(live, held)
            if digest(live) != digest(held):
                raise ValueError('Incomplete archive; retain the live file')
            live.unlink()
        receipts[ident] = {'sha256': digest(held), 'read_only_original_spec': str(held),
                           'former_dependencies': read(held)['after'], 'original_resources': read(held)['resources']}
    if originals != {str(p): digest(p) for p in protected}:
        raise ValueError('The independent B and common-hardware HUG specifications changed')
    value = {'status': 'HISTORICAL_DRIVOR_A_LONG_CANCELLED_BEFORE_ANY_CLAIM', 'time': utc(),
             'scope': 'fixed16 already running on h36; remove 264 and their aggregates only',
             'historical_only': {'arm': preceding['arm'], 'fixed16_task': GATE, 'fixed16_receipt': preceding['native_gate']},
             'next_A_reference': 'the exact same three recorded human-BC teachers and six generators as final B',
             'shared_source_diagnostics_unmodified': True, 'remaining_264_release_marker_absent': True,
             'unclaimed_task_archive': receipts, 'protected_production_task_sha256': originals}
    write(ARCHIVE/'receipt.json', value)
    write(HOME/'held-for-same-GT-reference.json', value)
    print(ARCHIVE/'receipt.json', flush=True)


if __name__ == '__main__':
    main()
