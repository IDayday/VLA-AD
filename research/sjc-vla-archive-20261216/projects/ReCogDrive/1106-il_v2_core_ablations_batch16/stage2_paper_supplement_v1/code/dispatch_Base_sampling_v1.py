"""Prioritize the native Base sampling feedback; no A model is trained."""
from pathlib import Path
import static_workflow_dispatch_v1 as queue
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent


def main():
    queue.GROUP = 'b16_s2_Base_sampling_v1'
    library = ROOT / 'libraries/S202_BASE33/COMPLETE.json'
    folder = B16 / 'feedback/S2/S202_BASE33/K32'
    assert read(folder / 'DSW_GATE.json')['status'] == 'PASS_B13_IL_FULL_FEEDBACK_DSW'
    codes = [Path(row['path']) for row in read(ROOT / 'resources/DYNAMIC_FEEDBACK_BUILD_V1.json')['files']]
    codes += [ROOT / 'code/static_workflow_dispatch_v1.py', ROOT / 'code/check_dynamic_policy_gate_v1.py',
              ROOT / 'code/s202_source_accept_v1.py']
    script = ROOT / 'code/dynamic_feedback_job_v1.py'
    real = queue.submit('b16_s2_Base33_real16_v1', 16, 160, 512, 134, [],
                        ['{python}', '-u', '-B', script, 'pool', '--library', library, '--scope', 'real16'], codes)
    gate = queue.submit('b16_s2_Base33_real16_accept_v1', 0, 8, 48, 128, [real],
                        ['{python}', '-u', '-B', ROOT / 'code/static_workflow_dispatch_v1.py',
                         'real16_accept', '--library', library], codes)
    shards = []
    for shard in range(16):
        shards.append(queue.submit(f'b16_s2_Base33_feedback_p{shard:02d}_v1', 16, 160, 512, 138, [gate],
                                    ['{python}', '-u', '-B', script, 'pool', '--library', library,
                                     '--pool', shard, '--world', '1024'], codes))
    policy = queue.submit('b16_s2_Base33_official_policy_gate_v1', 0, 8, 48, 130, shards,
                          ['{python}', '-u', '-B', ROOT / 'code/check_dynamic_policy_gate_v1.py', '--library', library], codes)
    merge = queue.submit('b16_s2_Base33_merge_v1', 0, 32, 128, 132, [policy],
                         ['{python}', '-u', '-B', script, 'merge', '--library', library], codes)
    accept = queue.submit('b16_s2_Base33_full_source_accept_v1', 0, 8, 64, 128, [merge],
                          ['{python}', '-u', '-B', ROOT / 'code/s202_source_accept_v1.py'], codes)
    save(ROOT / 'resources/S202_FEEDBACK_TASK_GRAPH_V1.json', dict(
        status='SUBMITTED_B16_S202_NATIVE_BASE_MULTISAMPLING_FEEDBACK', group=queue.GROUP,
        library=ref(library), tasks=[real, gate, *shards, policy, merge, accept],
        native_same_inputs_and_independent_noise=True,
        F_and_budget_matched_N_still_being_prepared=True, A_not_required=True,
        no_first_stage_task_changed=True))
    print('S202_BASE_SAMPLING_FEEDBACK_SUBMITTED', len(shards)+5, flush=True)


if __name__ == '__main__':
    main()
