"""Additional behavior proof after G2's strict score-vector tolerance failed.

Never changes the strict failure, runtime, weights, scoring, or scientific model.
The acceptance requires exact choices plus bitwise final G5 for all five noises
on the pre-existing four raw-image fixtures, rather than relaxing score epsilon.
"""
from b21_native_setup_v1 import *
import fcntl
import importlib.util


def main():
    lockpath = B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    lock = lockpath.open('a+'); fcntl.flock(lock, fcntl.LOCK_EX)
    native_setup('deployment/G2_SEMANTIC_V2')
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    from b21_deployment_bundle_v1 import prepare
    from b21_raw_prefix_v3 import Cases
    from b13_il_library import Inputs
    from b10_driver_teacher import sample_chain
    from b8s2_model_v1 import KEYS
    from b21_F_train_v2 import proxy
    group = 'G2_INITIAL_ONLY'
    entry_path = prepare(group); entry = read(entry_path)
    proof_path = ROOT / group / 'deployment/v2/SEMANTIC_REPLAY.json'
    assert not proof_path.exists()
    spec = importlib.util.spec_from_file_location('b21_private_semantic_runtime', ROOT / 'code/b21_deployment_runtime_v1.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    runtime = module.Runtime(entry)
    cfg = read(entry['config']['path']); workflow = Path(cfg['workflow_root'])
    frozen = read(entry['scorer_freeze']['path'])
    chosen = next(r for r in read(workflow / 'F_choices/TUNE/formal/COMPLETE.json')['rows'] if r['epoch'] == frozen['epoch'])
    choices = np.load(chosen['result']['path'])
    choice_indices = choices['indices']; choice_values = choices['choice']; choice_scores = choices['scores']
    lookup = {int(i): j for j, i in enumerate(choice_indices)}
    pred = read(workflow / 'predictions' / cfg['name'] / 'TRAIN_TUNE/COMPLETE.json')
    summaries = np.load(pred['result']['path'])
    summary_values = summaries['trajectories']
    summary_lookup = {int(i): j for j, i in enumerate(summaries['indices'])}
    scene_proof = read(ROOT / 'shared_prefix/scenes_v1/COMPLETE.json')
    scenes = np.load(scene_proof['scene'], mmap_mode='r')
    egos = np.load(scene_proof['ego'], mmap_mode='r')
    cases = Cases(); inputs = Inputs(cfg['driver_conditions'])
    ids = [cases.data['indices']['TUNE'][j] for j in [0, 1, 100, 101]]
    bank = np.load(read(entry['library']['path'])['artifact']['path'])['delta']
    rows = []
    with torch.no_grad():
        for index in ids:
            case = cases.one(index); original = inputs.one(index)
            payload = module.payload(case)
            result = runtime.run(payload, variant='batch_kv_overlap', keep=True)
            errors = dict(interface=float(abs(runtime.last['z'].numpy()[0]-original['z']).max()),
                aux=float(abs(runtime.last['aux'].numpy()[0]-original['aux']).max()),
                physical_library=float(abs(runtime.last['delta'].numpy()[0]-bank).max()),
                scores=float(abs(runtime.last['scores'].numpy()[0]-choice_scores[lookup[index]]).max()),
                scene=float(abs(runtime.last['scene'].numpy()[0]-scenes[index]).max()),
                ego=float(abs(runtime.last['ego'].numpy()[0]-egos[index]).max()))
            assert errors['interface'] < 2e-4 and errors['aux'] < 1e-6 and errors['physical_library'] == 0
            assert np.array_equal(runtime.last['mask'].numpy()[0], original['mask'])
            assert errors['scene'] < 2e-4 and errors['ego'] < 2e-4
            assert result['choice'] == int(choice_values[lookup[index]])
            qref = runtime.parts['position'](torch.tensor(summary_values[summary_lookup[index]], device='cuda')[None].flatten(-2))
            errors['query'] = float(abs(runtime.last['q'].numpy()-qref.cpu().numpy()).max())
            assert errors['query'] < 2e-4
            selected_z = torch.tensor(original['z'], device='cuda')[None]
            selected_z += torch.tensor(original['mask'], device='cuda')[None, :, None]*torch.tensor(bank[result['choice']], device='cuda')[None, None]
            aux = torch.tensor(original['aux'], device='cuda')[None]
            noises = []
            for noise in range(5):
                actual = result if noise == 0 else runtime.run(payload, variant='batch_kv_overlap', output_noise=noise)
                assert actual['choice'] == result['choice']
                _, expected = sample_chain(runtime.head, selected_z, aux, case['token'], noise=noise)
                a = np.asarray(actual['trajectory'], np.float32); b = expected.cpu().numpy()
                if b.ndim == a.ndim + 1 and b.shape[0] == 1:
                    b = b[0]
                assert a.shape == b.shape, (a.shape, b.shape)
                exact = np.array_equal(a, b)
                noises.append(dict(noise=noise, bitwise_equal=exact, maximum_error=float(abs(a-b).max())))
                assert exact, (index, noise, noises[-1])
            rows.append(dict(index=index, token=case['token'], choice=result['choice'],
                maximum_errors=errors, final_original_G_all_five_noises=noises))
            print('B21_G2_RAW_BEHAVIOR_EQUAL_ALL_FIVE', index, errors, flush=True)
        # This isolates native F batch shape from behavioral-summary generation.
        # Re-evaluate every TUNE cached behavior in batch1; expert axis remains33.
        changes = []; maxscore = 0.
        for j, index in enumerate(choice_indices):
            index = int(index)
            q = runtime.parts['position'](torch.tensor(summary_values[summary_lookup[index]], device='cuda')[None].flatten(-2))
            h = runtime.parts['attention'](q, torch.tensor(np.asarray(scenes[index]), device='cuda')[None])
            h = h + torch.tensor(np.asarray(egos[index]), device='cuda')[None]
            logits = torch.stack([runtime.parts['heads'][k](h).squeeze(-1) for k in KEYS], -1)
            score = proxy(logits).cpu().numpy()[0]
            maxscore = max(maxscore, float(abs(score-choice_scores[j]).max()))
            choice = int(score.argmax())
            if choice != int(choice_values[j]):
                changes.append(dict(index=index, singleton=choice, formal=int(choice_values[j])))
            if j % 2048 == 0:
                print('B21_G2_F_SINGLETON_TUNE_PROGRESS', j, len(choice_indices), len(changes), flush=True)
    result = dict(status='PASS_B21_G2_STRONGER_BEHAVIOR_REPLAY' if not changes else 'COLLECTED_B21_G2_SINGLETON_CHOICE_DIFFERENCES_REQUIRES_REVIEW',
        time=stamp(), entry=ref(entry_path), rows=rows, one_DSW_card=True,
        no_TEST_used=True, own_bank_verified=True, original_G_trajectory_checked=True,
        strict_original_score_vector_gate_passed=False,
        strict_failure_preserved=ref(ROOT / 'resources/deployment_wait_dsw_v1/G2_INITIAL_ONLY_FAILED.json'),
        strict_failure_log=ref(ROOT / 'resources/deployment_wait_dsw_v1/G2_INITIAL_ONLY.log'),
        full_TUNE_F_singleton_comparison=dict(scenes=len(choice_indices),
            all_33_candidates_joint=True, changed_choices=changes, max_score_error=maxscore,
            source=ref(workflow / 'F_choices/TUNE/formal/COMPLETE.json')),
        original_runtime_and_weights_unchanged=True, no_score_tolerance_silently_relaxed=True,
        raw_trajectory_same_implies_same_metric_for_fixed_environment=True,
        complete_raw_TEST_not_run=True, not_a_formal_latency_measurement=True,
        parameter_counts=runtime.parameter_counts,
        original_runtime_operations_derivation=ref(ROOT / 'engineering/DEPLOYMENT_RUNTIME_DERIVATION_V1.json'))
    save(proof_path, result)
    assert not changes, changes[:20]
    save(ROOT / group / 'deployment/v1/DSW_RAW_REPLAY.json', dict(result,
        status='PASS_B21_OWN_DEPLOYMENT_RAW_IMAGE_REPLAY',
        strengthened_semantic_replay=ref(proof_path),
        original_strict_score_epsilon_not_reported_as_passed=True))
    print('B21_G2_STRONGER_BEHAVIOR_GATE_ACCEPTED', maxscore, flush=True)


if __name__ == '__main__':
    main()
