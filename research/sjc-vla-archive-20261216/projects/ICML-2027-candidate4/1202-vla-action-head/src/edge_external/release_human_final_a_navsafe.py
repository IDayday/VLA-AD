"""Release the fixed two-pool A run once the accepted gate and hard B priority are secured."""

from gtrs_teacher_source import TASK, digest, read, utc, write
import human_final_a_navsafe as final
from promote_navsafe_balanced import POOL, task_file


HARD = 'c4-e4-human-v2-reactive-transfer-hug-hard-h36'
B = 'human-v2-e40-a00'
TRANSFER = TASK/'runtime/edge-target-explore/human-v2-reactive-transfer'


def main():
    proof = final.HOME/'matched-gate/complete.json'
    fixed = final.BASE+'gate-v1'
    state = read(POOL/'results'/f'{fixed}.json')
    accepted = read(proof)
    if (state['status'] != 'COMPLETE' or accepted['scenes'] != 16 or accepted['main'] != final.NAME
            or not accepted['first_camera_history_and_state_verified_on_each_case']):
        raise ValueError('The actual human A gate must cover the whole fixed original 16')
    final.verify_runtime_placement('gate')
    criteria = read(TRANSFER/'selection.json')['exact_roles']
    if (not criteria[B]['B_dual_eligible'] or criteria[B]['v2']<92 or criteria[B]['NavHard']<45
            or sum(r['B_dual_eligible'] for r in criteria.values())!=1):
        raise ValueError('Confirm the only dual-qualified same-human B before opening the queue')
    hard_code = read(task_file(HARD))
    hard = read(TRANSFER/'hard-ready.json')
    if not hard['passed'] or hard['real_actor_weights']!=criteria[B]['policy']:
        raise ValueError('The fixed and truly smoke-tested hard B must be runnable')
    final.paired.project_file(hard['same_actor_real_DSW_run'])
    job_index = hard_code['argv'].index('--job')+1
    if fixed not in hard_code['after'] or hard_code['priority']>=-20 or hard_code['argv'][job_index]!=final.SECOND_DLC:
        raise ValueError('The hard B must get the first clean h36 slot before A')
    queue = read(final.HOME/'queue.json')
    gpus = {}
    for i,node in final.POOL_NODES.items():
        task = final.BASE+f'pooled-{i:02}-{i+1:02}-v1'
        path = task_file(task)
        cfg = read(path)
        if digest(path)!=queue['tasks'][task] or cfg['argv'][cfg['argv'].index('--job')+1]!=node:
            raise ValueError('The original signed two-node A cohort has changed')
        if (POOL/'claims'/task).exists():
            raise ValueError('Unexpected claim before the original fixed release')
        gpus[task] = {'node':node,'task_sha256':digest(path)}
    if final.APPROVED.is_file():
        raise ValueError('This scientific configuration was already released')
    write(final.APPROVED, {'role':final.NAME,'date':utc(),'same_human_AB_dynamic_pool':True,
        'verified_team_gate':final.native.local.reference(proof),'closed_loop_alternative_A_replacement_seen':False,
        'h36_hard_B_has_formal_priority':{'task':HARD,'sha256':digest(task_file(HARD))},
        'hard_native_DSW':final.native.local.reference(TRANSFER/'hard-ready.json'),
        'h36_and_1y_A_workloads':gpus})
    print(final.APPROVED, flush=True)


if __name__ == '__main__':
    main()
