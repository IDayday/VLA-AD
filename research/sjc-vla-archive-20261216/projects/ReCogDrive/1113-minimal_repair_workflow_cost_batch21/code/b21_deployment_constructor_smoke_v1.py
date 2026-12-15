"""Engineering only: historical learned weights are fixtures, never formal initialization."""
from b21_native_setup_v1 import *
import fcntl, importlib.util


def main():
    lockpath = B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    lock = lockpath.open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX)
    native_setup('deployment_constructor_engineering')
    import numpy as np, torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    module_path = ROOT / 'code/b21_deployment_runtime_v1.py'
    spec = importlib.util.spec_from_file_location('b21_own_runtime_constructor_smoke', module_path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    old = read(REPRO / 'METHOD_SPEC.json')['final']
    entry = dict(config=ref(ROOT / 'configs/G2_INITIAL_ONLY.json'),
        library=ref(ROOT / 'G2_INITIAL_ONLY/library/v1/COMPLETE.json'),
        auxiliary=old['auxiliary'], scorer=old['scorer'], engineering_only=True,
        historical_learned_weights_are_only_constructor_fixtures=True)
    runtime = module.Runtime(entry)
    from b21_raw_prefix_v3 import Cases
    cases = Cases(); index = int(cases.data['indices']['TUNE'][0]); case = cases.one(index)
    result = runtime.run(module.payload(case), variant='batch_kv_overlap', keep=True)
    bank = np.load(read(entry['library']['path'])['artifact']['path'])['delta']
    assert np.array_equal(runtime.last['delta'].numpy()[0], bank)
    assert result['candidates'] == 33 and np.isfinite(np.asarray(result['trajectory'])).all()
    save(ROOT / 'engineering/DEPLOYMENT_CONSTRUCTOR_SMOKE_V1.json', dict(
        status='PASS_OWN_G2_LIBRARY_AND_RAW_RUNTIME_ENGINEERING_ONLY', time=stamp(),
        runtime=ref(module_path), helper=ref(ROOT / 'code/affine_kv.py'),
        entry=entry, raw_TUNE_index=index, own_G2_physical_biases_exact=True,
        historical_learned_weights_loaded_only_for_engineering_fixture=True,
        no_formal_training_or_deployment_acceptance=True, no_ordinary_score_or_latency_claim=True,
        actual_G1_and_G2_weights_still_require_their_own_raw_replay=True))
    print('B21_OWN_G2_RAW_CONSTRUCTOR_ENGINEERING_PASS', index, flush=True)


if __name__ == '__main__':
    main()
