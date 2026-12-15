"""Own single-GPU real update checks; no public DLC task or formal weights."""
from vis_common_v1 import *
import fcntl
import subprocess
import time


def main():
    folder = ROOT / 'engineering/DSW_training_v1'
    folder.mkdir(parents=True, exist_ok=True)
    lockpath = B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    lock = lockpath.open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX)
    for mode in ['NO_DINO', 'REUSE_RCD']:
        proof = folder / (mode + '.json')
        if proof.exists():
            assert read(proof)['status'] == 'PASS_VISUAL_F_REAL_DSW_UPDATE'
            continue
        logpath = folder / (mode + '.log')
        start = time.perf_counter()
        with logpath.open('x') as log:
            argv = [sys.executable, '-u', '-B', str(ROOT / 'code/vis_train_v1.py'),
                '--mode', mode, '--scope', 'DSW_TWO_UPDATES_V1', '--steps', '2', '--world', '1']
            subprocess.run(argv, env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1'),
                stdout=log, stderr=subprocess.STDOUT, check=True)
        cfg = read(ROOT / 'configs' / (mode + '.json'))
        run = Path(cfg['workflow_root']) / 'F/DSW_TWO_UPDATES_V1'
        cost = read(run / 'rank00_COST.json')
        assert cost['updates'] == 2 and cost['valid_local_exposures'] == 128
        assert cost['world'] == 1 and cost['engineering_only']
        init = read(run / 'INITIALIZATION.json')
        first = read(run / 'epoch1/rank00_EXPOSURE.json')
        assert first['parameters_with_nonzero_gradient'] > 0
        if mode == 'REUSE_RCD':
            assert cost['adapter_parameters'] > 0
            assert any(v['name'].startswith('adapter.') and v['gradient_nonzero'] for v in first['gradient_activity'])
        else:
            assert cost['adapter_parameters'] == 0
        assert read(run / 'epoch0/COMPLETE.json')['weights'] != read(run / 'epoch1/COMPLETE.json')['weights']
        save(proof, dict(status='PASS_VISUAL_F_REAL_DSW_UPDATE', time=stamp(), mode=mode,
            world=1, exposure=ref(run / 'epoch1/rank00_EXPOSURE.json'),
            initialization=ref(run / 'INITIALIZATION.json'), cost=ref(run / 'rank00_COST.json'),
            log=ref(logpath), elapsed_seconds=time.perf_counter()-start,
            no_formal_model_claim=True, true16_and_raw_vision_identity_still_required=True))
        print('VISUAL_DSW_TRAINING_PASS', mode, cost['nominal_trainable_parameters'], flush=True)
    save(folder / 'COMPLETE.json', dict(status='PASS_BOTH_VISUAL_F_DSW_TRAINING_GATES', time=stamp(),
        rows=[ref(folder / (m + '.json')) for m in ['NO_DINO', 'REUSE_RCD']],
        not_formal_training_or_raw_visual_identity_acceptance=True))
    print('VISUAL_BOTH_DSW_REAL_UPDATE_GATES_PASS', flush=True)


if __name__ == '__main__':
    main()
