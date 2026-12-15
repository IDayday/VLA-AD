"""Wait silently for each own TUNE freeze, then run its one-card raw deployment gate."""
from b21_common_v1 import *
import fcntl, subprocess


def main():
    folder = ROOT / 'resources/deployment_wait_dsw_v1'
    folder.mkdir(parents=True, exist_ok=True)
    singleton = (folder / 'watch.lock').open('a+')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lockpath = B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    groups = ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']
    while True:
        for group in groups:
            complete = ROOT / group / 'deployment/v1/DSW_RAW_REPLAY.json'
            freeze = ROOT / group / 'workflow_v1/F_FROZEN_SELECTION.json'
            if complete.exists() or not freeze.exists():
                continue
            gpu_lock = lockpath.open('a+')
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            try:
                assert read(freeze)['uses_TEST'] is False
                logpath = folder / (group + '.log')
                with logpath.open('x') as log:
                    child = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'code/b21_deployment_bundle_v1.py'),
                        'replay', '--group', group], env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1'),
                        stdout=log, stderr=subprocess.STDOUT)
                    rc = child.wait()
                if rc:
                    save(folder / (group + '_FAILED.json'), dict(status='DEPLOYMENT_DSW_GATE_FAILED_REQUIRES_REVIEW',
                        time=stamp(), group=group, returncode=rc, log=str(logpath)))
                    raise RuntimeError((group, rc, str(logpath)))
                assert read(complete)['status'] == 'PASS_B21_OWN_DEPLOYMENT_RAW_IMAGE_REPLAY'
                print('B21_OWN_DEPLOYMENT_ACCEPTED', group, flush=True)
            finally:
                fcntl.flock(gpu_lock, fcntl.LOCK_UN)
                gpu_lock.close()
        passed = [g for g in groups if (ROOT / g / 'deployment/v1/DSW_RAW_REPLAY.json').exists()]
        save(folder / 'LIVE.json', dict(status='WAITING_OWN_A_AND_FULL_TUNE_FREEZE' if len(passed) < 2 else 'COMPLETE',
            time=stamp(), pid=os.getpid(), passed=passed, waiting=[g for g in groups if g not in passed]), replace=True)
        if len(passed) == 2:
            save(ROOT / 'manifests/FINAL_MODELS.json', dict(status='PASS_B21_TWO_OWN_DEPLOYABLE_MODEL_BUNDLES', time=stamp(),
                rows=[dict(group=g, entry=ref(ROOT / g / 'deployment/v1/ENTRY.json'),
                    raw_DSW_gate=ref(ROOT / g / 'deployment/v1/DSW_RAW_REPLAY.json')) for g in groups],
                final_full_evaluation_and_cost_acceptance_separate=True,
                no_resource_release_authorized_by_this_marker=True))
            print('B21_BOTH_DEPLOYABLE_MODEL_MANIFESTS_READY', flush=True)
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
