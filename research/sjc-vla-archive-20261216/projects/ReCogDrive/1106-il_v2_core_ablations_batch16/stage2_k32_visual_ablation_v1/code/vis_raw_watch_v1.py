"""Wait for each own accepted model, DSW raw gate, then queue real16 timing."""
from vis_common_v1 import *
import fcntl
import subprocess
import time
from vis_dispatch_prepare_and_train_v2 import submit


def promote(mode):
    accepted = ROOT / 'acceptance' / (mode + '_MODEL_V1.json')
    if not accepted.exists():
        return False
    assert read(accepted)['status'] == 'PASS_VISUAL_F_FULL_SCIENTIFIC_AND_COURSE_ACCEPTANCE'
    spec = ROOT / 'deployment_v1' / 'specs' / (mode + '.json')
    name = 'VIS_' + mode
    if not spec.exists():
        save(spec, dict(name=name, mode=mode, no_A_library_feedback_retraining=True,
            accepted_model=ref(accepted), main_reference=ref(B16 / 'resources/NEW_BASELINE.json')))
    folder = ROOT / 'deployment_v1' / name
    gate = folder / 'card00/DSW' / name / 'COMPLETE.json'
    if not gate.exists():
        lockpath = B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
        lockpath.parent.mkdir(parents=True, exist_ok=True)
        lock = lockpath.open('a+'); fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            logpath = ROOT / 'logs' / (name + '_RAW_DSW_V1.log')
            with logpath.open('x') as log:
                cmd = [sys.executable, '-u', '-B', str(ROOT / 'code/vis_deployment_v1.py')]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1')
                if not (folder / 'PROTOCOL.json').exists():
                    subprocess.run(cmd + ['prepare', '--spec', str(spec)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(cmd + ['worker', '--spec', str(spec), '--scope', 'DSW'],
                    env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN); lock.close()
    assert read(gate)['status'] == 'PASS_B13_RAW_DEPLOYMENT_DSW'
    graph = ROOT / 'resources' / (mode + '_RAW_DAG_V1.json')
    if graph.exists():
        return True
    code = [ROOT / 'code' / n for n in ['vis_common_v1.py', 'vis_model_v1.py',
        'vis_deployment_runtime_v1.py', 'vis_deployment_v1.py']]
    prefix = 'b16_vis_k32_' + mode.lower() + '_raw'
    actual = submit(prefix + '_actual16_v1', 16, 128, 256, [], code,
        [ROOT / 'code/vis_deployment_v1.py', 'launch', '--spec', spec, '--scope', 'REAL16'],
        [(gate, 'PASS_B13_RAW_DEPLOYMENT_DSW')])
    formal = submit(prefix + '_formal_v1', 16, 128, 256, [actual], code,
        [ROOT / 'code/vis_deployment_v1.py', 'launch', '--spec', spec, '--scope', 'formal'])
    audit = submit(prefix + '_accept_v1', 0, 16, 96, [formal], code,
        [ROOT / 'code/vis_deployment_v1.py', 'audit', '--spec', spec])
    save(graph, dict(status='SUBMITTED_VISUAL_RAW_16_REPLICAS_AND_TRUE_SCORE', time=stamp(), mode=mode,
        tasks=[actual, formal, audit], raw_images=True, same_predeclared_128_panel=True,
        no_DINO_execution=True, original_visual_forward_once=True, GPU_priority=40, CPU_priority=39))
    print('VISUAL_RAW_DSW_PASS_AND_ACTUAL16_SUBMITTED', mode, flush=True)
    return True


def main():
    folder = ROOT / 'resources/raw_watch_v1'; folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'watch.lock').open('a+'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = None
    while True:
        ready = []
        for mode in ['NO_DINO', 'REUSE_RCD']:
            promote(mode)
            if (ROOT / 'deployment_v1' / ('VIS_' + mode) / 'ACCEPTANCE.json').exists():
                ready.append(mode)
        if ready != previous:
            print('VISUAL_RAW_ACCEPTED_MODELS', ready, flush=True); previous = ready
        save(folder / 'LIVE.json', dict(status='WAITING_OWN_SCIENCE_AND_RAW_GATE', time=stamp(),
            pid=os.getpid(), raw_accepted=ready), replace=True)
        if len(ready) == 2:
            save(folder / 'COMPLETE.json', dict(status='PASS_BOTH_VISUAL_SCIENCE_AND_RAW_RESULTS_READY_NOT_FINAL_REPORT', time=stamp()))
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
