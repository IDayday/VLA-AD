"""Foreground file readiness wait; cloud queue wait stays the public facility's job.

After real HELLO/LIVE appear, invoke the existing exact identity/resource checks
and bind through the public pool. No worker restart or global queue changes.
"""
from b19_common import *
import argparse
import fcntl
from b19_replacement_admission_v1 import main as admit, PAIR, POOL


def main(args):
    allowed = {row['job'] for row in read(PAIR / 'AUTHORIZATION_V1.json')['nodes']}
    assert set(args.jobs) <= allowed and len(set(args.jobs)) == len(args.jobs)
    dest = Path(args.run_dir).resolve()
    assert dest.is_relative_to(PAIR.resolve())
    dest.mkdir(parents=True, exist_ok=False)
    end, done = time.monotonic() + args.timeout_seconds, set()
    print('B19_REPLACEMENT_HELLO_WAIT_STARTED', json.dumps(args.jobs), flush=True)
    while time.monotonic() < end:
        for job in args.jobs:
            if job in done:
                continue
            folder = POOL / 'nodes' / (job + '-master-0')
            hello_path, live_path = folder / 'HELLO.json', folder / 'LIVE.json'
            if not hello_path.exists() or not live_path.exists():
                continue
            hello, live = read(hello_path), read(live_path)
            age = (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(live['time'])).total_seconds()
            if age >= 120 or live['status'] not in {'UNBOUND', 'READY_IDLE', 'COMPUTING'}:
                continue
            assert hello['instance_id'] == live['instance_id'] == job
            # Serializes inventory updates with other invocations of this waiter.
            with (PAIR / 'admission_inventory.lock').open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                admit(job)
            done.add(job)
        save(dest / 'LIVE.json', dict(status='ACTIVE_EXACT_REPLACEMENT_HELLO_WAIT_AND_ADMISSION',
            time=stamp(), pid=os.getpid(), jobs=args.jobs, admitted=sorted(done),
            remaining=sorted(set(args.jobs) - done), no_cloud_polling_while_files_absent=True), replace=True)
        if len(done) == len(args.jobs):
            save(dest / 'COMPLETE.json', dict(status='PASS_ALL_REQUESTED_AUTHORIZED_REPLACEMENTS_ADMITTED',
                time=stamp(), jobs=sorted(done), proofs=[ref(PAIR / 'admissions' / job / 'BOUND_V1.json') for job in sorted(done)],
                exact_existing_resource_and_identity_checks_reused=True,
                new_node_specific_model_smoke_not_claimed=True))
            print('B19_REPLACEMENT_HELLO_ADMISSION_COMPLETE', flush=True)
            return
        time.sleep(15)
    save(dest / 'ATTENTION.json', dict(status='WAITING_REPLACEMENT_HELLO_TIMEOUT_REQUIRES_REVIEW',
        time=stamp(), jobs=args.jobs, admitted=sorted(done), remaining=sorted(set(args.jobs) - done)))
    raise TimeoutError('Replacement HELLO/LIVE not ready before the bounded file wait; inspect public cloud state.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', nargs='+', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--timeout-seconds', type=int, default=7200)
    main(parser.parse_args())
