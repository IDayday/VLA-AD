"""Use the recovered AlpaSim two-lane gate for only its remaining unclaimed shards."""

from datetime import datetime, timezone
import os
from time import sleep

from alpa_two_lane_port_retry import PROOF as ACCEPTED
from interleave_campaigns import ALPA, ALPA_AGG, ALPA_GATE, ALPA_SRC, DLC, HERE, RELEASE, TASK, read, sha, write
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from submit_campaign import BASELINE, submit


RECOVERY = 'c4-e4-alpa-two-lane-gate-port-retry-v4'
ARCHIVE = TASK / 'records/edge-cluster/edge-external-alpa-recovery-promotion-v4'
READY = ARCHIVE / 'receipt.json'
STAGED_SOURCE = ('alpa_two_lane_port_retry.sh', 'alpa_two_lane_port_retry.py', 'alpa_two_lane_recovery.py', *ALPA_SRC)


def promote():
    selection = read(RELEASE)['production']
    proof = read(ACCEPTED)
    if (proof['status'] != 'EQUIVALENT_TWO_LANE_FASTER' or proof['speedup'] <= 1 or proof['physical_gpu_count'] != 16
            or proof['paired_scenes'] != 32 or set(proof['serial_wave_proofs']) != {'serial-workers-00', 'serial-workers-16'}):
        raise ValueError('No conservative end-to-end throughput and equivalence receipt from all sixteen physical devices')
    old_ids = {i: f'c4-e4-alpa-paired-interleave-{i:02}-v3' for i in range(16)}
    audits = {i: f'c4-e4-alpa-rpc-interleave-{i:02}-v3' for i in old_ids}
    batches = {i: ALPA / f'two-lane-shard-interleave-{i:02}-v3' for i in old_ids}
    eligible = [i for i, ident in old_ids.items() if i and unclaimed(ident) and unclaimed(audits[i]) and not batches[i].exists()]
    if not eligible:
        return None
    original = [ALPA_AGG, *(old_ids[i] for i in eligible), *(audits[i] for i in eligible)]
    hashes = {ident: sha(task_file(ident)) for ident in original}
    if not unclaimed(ALPA_AGG) or any(read(task_file(ident))['group'] != 'c4-vla1202-edge' or sha(SPECS / f'{ident}.json') != digest
                                      for ident, digest in hashes.items()):
        raise ValueError('Existing frozen specifications do not match the authorized unclaimed campaign')

    ARCHIVE.mkdir(exist_ok=False)
    staged = []
    replacements = {}

    def remove(ident):
        path = task_file(ident)
        if not unclaimed(ident) or sha(path) != hashes[ident]:
            raise ValueError(f'Specification changed before archive: {ident}')
        os.rename(path, ARCHIVE / f'{ident}.json')

    def reissue(ident, command, files, *, gpus, priority, job, dependencies, inputs):
        submit(ident, command, [HERE / name for name in files], gpus=gpus, priority=priority, job=job,
               deps=dependencies, gates=[READY, *inputs])
        staged.append(ident)

    try:
        for i in eligible:
            earlier = old_ids[i]
            orig = selection[earlier]
            replacement = earlier.removesuffix('v3') + 'v4'
            command = ['bash', 'src/edge_external/alpa_two_lane_port_retry.sh', 'full', '--shard', i]
            reissue(replacement, command, STAGED_SOURCE, gpus=16, priority=orig['priority'], job=orig['job'],
                    dependencies=[RECOVERY], inputs=[ACCEPTED])
            replacements[i] = replacement

        for i in tuple(replacements):
            if unclaimed(old_ids[i]) and unclaimed(audits[i]) and not batches[i].exists():
                remove(old_ids[i])
        # A public worker may have cached a ready list before the queue file moved.
        # Leave the new tasks gated until older in-flight claims have settled.
        sleep(8)
        for i in tuple(replacements):
            earlier, replacement = old_ids[i], replacements[i]
            source = ARCHIVE / f'{earlier}.json'
            if not source.is_file() or not unclaimed(earlier) or batches[i].exists():
                if source.is_file() and not task_file(earlier).exists():
                    copy_exact(source, task_file(earlier))
                os.rename(task_file(replacement), ARCHIVE / f'{replacement}.superseded.json')
                staged.remove(replacement)
                del replacements[i]
        if not replacements:
            return None
        for i, replacement in replacements.items():
            task = audits[i]
            remove(task)
            command = ['bash', 'src/edge_external/alpa_cpu.sh', 'alpa_accept_rpc.py', batches[i]]
            reissue(task, command, ('alpa_cpu.sh', 'alpa_accept_rpc.py'), gpus=0, priority=-13,
                    job=selection[old_ids[i]]['job'], dependencies=[replacement], inputs=[batches[i] / 'accepted.json'])
        remove(ALPA_AGG)
        active = {i: replacements.get(i, ident) for i, ident in old_ids.items()}
        reissue(ALPA_AGG, ['bash', 'src/edge_external/alpa.sh', 'aggregate', ALPA / 'paired-aggregate-v1', '--arms', *BASELINE,
                           '--batches', ALPA / 'paired-gate-v1', *batches.values()], ALPA_SRC, gpus=0, priority=-13, job=DLC,
                dependencies=[ALPA_GATE, *active.values()], inputs=[])
        archived = {ident: digest for ident, digest in hashes.items() if (ARCHIVE / f'{ident}.json').is_file()}
        if any(sha(ARCHIVE / f'{ident}.json') != digest for ident, digest in archived.items()):
            raise ValueError('Original queue signatures failed archival verification')
        write(READY, {'time_utc': datetime.now(timezone.utc).isoformat(), 'proof_sha256': sha(ACCEPTED),
                      'eligible_replacements': replacements, 'active_gpu_tasks': active, 'preserved_cpu_audit_tasks': audits,
                      'original_specs_sha256': archived, 'new_specs_sha256': {ident: sha(task_file(ident)) for ident in staged},
                      'unchanged_alpa_eval_scope': 875, 'production_manifest_sha256': sha(RELEASE)})
    except BaseException:
        for ident in reversed(staged):
            if not unclaimed(ident):
                raise RuntimeError(f'The unfinished replacement unexpectedly became runnable: {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.cancelled.json')
        for ident in original:
            archived = ARCHIVE / f'{ident}.json'
            if archived.is_file() and not task_file(ident).exists() and sha(archived) == hashes[ident]:
                copy_exact(archived, task_file(ident))
                copy_exact(archived, SPECS / f'{ident}.json')
        raise
    return READY


if __name__ == '__main__':
    result = promote()
    if result is not None:
        print(result)
