"""One local five-minute content check for each frozen full-TRAIN run."""
from native_common_v1 import *
import subprocess

EXPERIMENTS = ['S219', 'S220', 'S221', 'S222', 'S223', 'S224', 'S221_S10', 'S222_H25']


if __name__ == '__main__':
    print('NATIVE_FULL_GENERATION_CONTENT_WATCH_ACTIVE', os.getpid(), flush=True)
    while True:
        completed = 0
        for exp in EXPERIMENTS:
            pointer = ROOT / f'selection/{exp}/CURRENT_REVIEW.json'
            review_path = Path(read(pointer)['path']) if pointer.exists() else ROOT / f'selection/{exp}/CURVE_REVIEW_V1.json'
            if not review_path.exists():
                continue
            review = read(review_path)
            if review['status'] != 'FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE':
                continue
            segment = review['selected_segment']
            base = ROOT / f'evaluation/{exp}/segment{segment:02d}/TRAIN/generation'
            if (base / 'EARLY_CONTENT_ACCEPTANCE_V1.json').exists():
                completed += 1
                continue
            launched = base / 'launch_v4'
            if launched.exists() and (time.time() - launched.stat().st_mtime >= 300 or (base / 'COMPLETE.json').exists()):
                result = subprocess.run([sys.executable, '-u', '-B', str(ROOT / 'code/native_early_full_generation_accept_v1.py'), exp], capture_output=True, text=True)
                if result.returncode:
                    raise RuntimeError(dict(experiment=exp, output=result.stdout[-2000:], error=result.stderr[-2000:]))
                print(result.stdout.strip(), flush=True)
        save(ROOT / 'resources/FULL_GENERATION_CONTENT_WATCH_LIVE_V1.json', dict(
            status='ACTIVE_EARLY_GENERATION_CONTENT_CHECKS', pid=os.getpid(),
            time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            completed=completed, total=8, public_or_cloud_queries=False), replace=True)
        if completed == 8:
            print('ALL_EIGHT_NATIVE_FULL_GENERATION_EARLY_CHECKS_COMPLETE', flush=True)
            break
        time.sleep(60)
