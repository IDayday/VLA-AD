"""Measure unchanged K2/K3 formal kernels; do not add work to the scientific budget."""
from pathlib import Path
import argparse, datetime, json, os, resource, subprocess, sys, time

R = Path(__file__).resolve().parents[1]


def main(a):
    cfg = json.loads(Path(a.config).read_text())
    assert cfg['K'] in [2, 3] and cfg['seed'] == 20261027
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    assert len(devices) == 16 and len(set(devices)) == 16
    if a.stage == 'score':
        argv = [sys.executable, '-u', '-B', str(R / 'code/score_launch_v2.py'), '--config', a.config]
    else:
        argv = [sys.executable, '-u', '-B', str(R / 'code/train_job.py'), a.stage, '--config', a.config]
    dest = Path(cfg['workflow_root']) / 'measured_stages' / (a.stage + '_v1.json')
    assert not dest.exists()
    before = resource.getrusage(resource.RUSAGE_SELF)
    prior = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    child = subprocess.Popen(argv)
    rc = child.wait()
    seconds = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_SELF)
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    CPU = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    CPU += end.ru_utime + end.ru_stime - prior.ru_utime - prior.ru_stime
    row = dict(status='COMPLETE_K23_MEASURED_STAGE' if rc == 0 else 'FAILED_K23_MEASURED_STAGE',
        stage=a.stage, started=started, ended=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        measured_wall_seconds=seconds, allocated_GPU_count=16, model_kernel_GPU_hours=seconds * 16 / 3600,
        actual_parent_and_reaped_children_CPU_seconds=CPU,
        peak_child_RSS_KiB=end.ru_maxrss, peak_GPU_bytes=None,
        peak_GPU_note='Unmodified legacy kernel has no per-rank GPU peak receipt; not substituted with a DSW measurement',
        command=argv, returncode=rc, scientific_kernels_unchanged=True,
        updated_parameters=33742467 if a.stage == 'train' else 5800966 if a.stage == 'score' else 0,
        global_optimizer_updates=4096 if a.stage == 'train' else 5364 if a.stage == 'score' else 0,
        valid_training_exposures=131072 if a.stage == 'train' else 343252 if a.stage == 'score' else 0,
        full_TUNE_epoch0_to4_and_final_TRAIN_TEST_included_in_score=True if a.stage == 'score' else False,
        reservation_and_peak_are_not_CPU_consumption=True,
        shared_prefix_and_official_feedback_cost_separate=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x') as f:
        json.dump(row, f, indent=2); f.write('\n')
    assert rc == 0, argv


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['train', 'predict', 'score'])
    p.add_argument('--config', required=True)
    main(p.parse_args())
