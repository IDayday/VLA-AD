"""Simulate cloud and workers and exercise the real public submit command locally."""
import errno
from datetime import timedelta
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import admit_second_dlc as adm


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=adm.RECORDS, prefix='synthetic-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pool_dir = self.root / 'pool'
        for directory in ('nodes', 'bindings', 'claims', 'tasks', 'results', 'invalid'):
            (self.pool_dir / directory).mkdir(parents=True)
        adm.atomic(self.pool_dir / 'POOL.json', dict(schema=1, kind='compute-pool',
            test_mode=False, shared_id='synthetic', workspace_relative_to_pool=str(adm.WORKSPACE)))
        adm.atomic(self.pool_dir / 'CONTROL.json', {'status': 'RUNNING'})
        self.pool = adm.Pool(self.pool_dir)
        self.calls = []
        self.receipt = self.root / 'admitted.json'
        self.admission = adm.Admission(self.pool, self.root, self.command, self.receipt)
        self.hello = self.worker(adm.NODE, adm.JOB)
        self.spec = adm.queue_task(self.pool, self.hello['fingerprint'], 1, self.root)

    def worker(self, node, job, name=adm.GPU_NAME, memory=adm.MEM_RAW,
               session='a' * 32, age=0, status='UNBOUND', shared='synthetic', boot_id='test-boot'):
        clock = (adm.now() - timedelta(seconds=age)).isoformat()
        identity = {'pid': 15, 'start_ticks': '500', 'boot': boot_id, 'pid_namespace': 'pid:[12]'}
        hello = dict(node=node, instance_id=job, shared_id=shared, cpu_ids=list(range(adm.CPU_RAW)),
            cpu_count=adm.CPU_RAW, memory_gb=memory, devices=adm.DEVICES, gpu_names=[name] * 16,
            gpu_groups=[], labels={'mode': 'production'}, python='python3', inherited_device_mask=None,
            test_mode=False)
        hello['fingerprint'] = adm.digest(hello | dict(boot=identity['boot'], pid_namespace=identity['pid_namespace']))
        hello.update(time=clock, session=session, identity=identity)
        path = self.pool_dir / 'nodes' / node
        adm.atomic(path / 'HELLO.json', hello)
        adm.atomic(path / 'BOOT.json', dict(time=clock, identity=identity, node=node, status='WORKER_RUNNING'))
        adm.atomic(path / 'LIVE.json', dict(time=clock, node=node, instance_id=job,
            session=session, identity=identity, status=status, tasks=[]))
        return hello

    def put_binding(self, hello, mem=adm.MEM_RESERVE):
        binding = dict(status='BOUND', time=adm.now().isoformat(), node=hello['node'],
            instance_id=hello['instance_id'], shared_id=hello['shared_id'], fingerprint=hello['fingerprint'],
            reserve_cpus=1, reserve_memory_gb=mem, expires_at=None, manual_instance_id_binding=True)
        adm.atomic(self.pool_dir / 'bindings' / f"{hello['node']}.json", binding)
        return binding

    def command(self, *args):
        self.calls.append(args[0])
        if args[0] == 'bind':
            self.assertEqual(args, ('bind', '--job-id', adm.JOB, '--node', adm.NODE,
                '--reserve-cpus', '1', '--reserve-mem-gb', '.25'))
            self.put_binding(adm.read(self.admission.folder / 'HELLO.json'))
            return 0
        self.assertEqual(args[0], 'submit')
        process = subprocess.run([str(adm.CLI), '--pool', str(self.pool_dir), '--workspace',
            str(adm.WORKSPACE), *args], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        return 116  # Simulate an ambiguous response after durable publication.

    def tick(self, state='Running', apply=True):
        return adm.tick(self.admission, lambda: {'status': state,
            'checked_at_utc': adm.now().isoformat()}, apply)['phase']

    def owner(self, spec, target=adm.NODE):
        allocated = dict(task=spec['id'], cpu_ids=[1, 2], devices=adm.DEVICES,
            memory_gb=adm.MEM_REQUEST, exclusive=True)
        task = adm.read(self.pool_dir / 'tasks' / f"{spec['id']}.json")
        owner = dict(time=adm.now().isoformat(), node=target, instance_id=adm.JOB,
            session=self.hello['session'], shared_id=self.pool.shared_id, allocation=allocated,
            task_digest=adm.digest(task))
        adm.atomic(self.pool_dir / 'claims' / spec['id'] / 'OWNER.json', owner)
        return owner

    def result(self, spec, owner, status='COMPLETE'):
        adm.atomic(self.pool_dir / 'results' / f"{spec['id']}.json", dict(
            status=status, time=adm.now().isoformat(), task=spec['id'], node=adm.NODE,
            returncode=0 if status == 'COMPLETE' else 1, allocation=owner['allocation'],
            task_digest=owner['task_digest']))

    def test_queuing_no_mutations_even_with_hello(self):
        self.assertEqual(self.tick('Queuing'), 'WAIT_CLOUD_RUNNING')
        self.assertEqual(self.calls, [])
        self.assertFalse((self.root / 'PERMIT.json').exists())

    def test_running_readonly(self):
        self.assertEqual(self.tick(apply=False), 'READY_TO_ADMIT')
        self.assertEqual(self.calls, [])

    def test_admission_claim_result_and_watcher_restart(self):
        peer = self.worker('dlc73kxsbupkbrtb-master-0', 'dlc73kxsbupkbrtb', status='COMPUTING')
        self.put_binding(peer, mem=.5)
        self.assertEqual(self.tick(), 'WAIT_ADMISSION_CLAIM')
        self.assertEqual(self.calls, ['bind', 'submit'])
        self.admission = adm.Admission(self.pool, self.root, self.command, self.receipt)
        self.worker(adm.NODE, adm.JOB, status='READY_IDLE', session='c' * 32)
        self.assertEqual(self.tick(), 'WAIT_ADMISSION_CLAIM')
        self.assertEqual(self.calls, ['bind', 'submit'])
        owner = self.owner(self.spec)
        self.assertEqual(self.tick(), 'WAIT_ADMISSION_RESULT')
        adm.atomic(self.pool_dir / 'claims' / self.spec['id'] / 'STARTED.json', dict(
            owner=owner, node_identity=self.hello['identity']))
        self.result(self.spec, owner)
        self.assertEqual(self.tick(), 'WAIT_PROJECT_ADMISSION_RECEIPT')
        adm.atomic(self.receipt, dict(job=adm.JOB, host=adm.NODE, utc=adm.now().isoformat(),
            devices=[adm.GPU_NAME] * 16, sources=[str(p) for p in adm.SOURCE_PATHS]))
        self.assertEqual(self.tick(), 'ADMITTED')
        self.assertEqual(adm.read(self.root / 'PERMIT.json')['status'], 'CLOSED')
        self.assertEqual(self.calls, ['bind', 'submit'])

    def test_wait_without_complete_current_preflight(self):
        (self.admission.folder / 'LIVE.json').unlink()
        self.assertEqual(self.tick(), 'WAIT_WORKER_PREFLIGHT')
        self.worker(adm.NODE, adm.JOB, age=100)
        self.assertEqual(self.tick(), 'WAIT_FRESH_WORKER')
        self.assertEqual(self.calls, [])

    def test_unbound_capable_other_then_bound_equal_wait(self):
        peer = self.worker('dlc-other-master-0', 'dlc-other')
        self.assertEqual(self.tick(), 'WAIT_NONUNIQUE_CAPACITY')
        self.put_binding(peer, mem=.25)
        self.assertEqual(self.tick(), 'WAIT_NONUNIQUE_CAPACITY')
        self.assertEqual(self.calls, [])

    def test_insufficient_ppu_cpu_memory_or_shared_identity_wait(self):
        self.worker(adm.NODE, adm.JOB, name='not-PPU')
        self.assertEqual(self.tick(), 'WAIT_TARGET_RESOURCES')
        self.worker(adm.NODE, adm.JOB, memory=1757.5)
        self.assertEqual(self.tick(), 'WAIT_TARGET_RESOURCES')
        self.worker(adm.NODE, adm.JOB, shared='wrong-share')
        self.assertEqual(self.tick(), 'WAIT_TARGET_IDENTITY')
        self.assertEqual(self.calls, [])

    def test_foreign_binding_and_claim_are_preserved(self):
        original = self.put_binding(self.hello, mem=.5)
        self.assertEqual(self.tick(), 'WAIT_BINDING_OWNERSHIP')
        self.assertEqual(adm.read(self.admission.binding_file), original)
        self.put_binding(self.hello)
        adm.atomic(self.pool_dir / 'claims' / 'other' / 'OWNER.json', {'node': adm.NODE})
        self.assertEqual(self.tick(), 'WAIT_NODE_OTHER_CLAIM')
        self.assertEqual(self.calls, [])

    def test_exact_known_binding_can_be_restored_after_boot_change(self):
        self.assertEqual(self.tick(), 'WAIT_ADMISSION_CLAIM')
        self.worker(adm.NODE, adm.JOB, session='e' * 32, boot_id='synthetic-new-boot')
        self.assertEqual(self.tick(), 'WAIT_ADMISSION_CLAIM')
        self.assertEqual(self.calls, ['bind', 'submit', 'bind', 'submit'])
        active = adm.read(self.root / 'PERMIT.json')
        self.assertNotEqual(active['status'], self.spec['requires_status'][0]['status'])

    def test_wrong_host_claim_never_admitted_or_retried(self):
        self.assertEqual(self.tick(), 'WAIT_ADMISSION_CLAIM')
        self.owner(self.spec, target='dlc-other-master-0')
        self.assertEqual(self.tick(), 'WAIT_CLAIM_OWNERSHIP')
        self.assertEqual(self.calls, ['bind', 'submit'])

    def test_one_retry_only_after_own_terminal_failure(self):
        self.assertEqual(self.tick(), 'WAIT_ADMISSION_CLAIM')
        self.result(self.spec, self.owner(self.spec), 'FAILED')
        self.assertEqual(self.tick(), 'WAIT_ADMISSION_CLAIM')
        second = adm.queue_task(self.pool, self.hello['fingerprint'], 2, self.root)
        self.result(second, self.owner(second), 'FAILED')
        self.assertEqual(self.tick(), 'WAIT_TASK_TERMINAL')
        self.assertEqual(self.calls, ['bind', 'submit', 'submit'])

    def test_transient_estale_retries_public_read(self):
        read_text = Path.read_text
        failure_count = 0
        def flaky(path, *args, **kwargs):
            nonlocal failure_count
            if path.name == 'HELLO.json' and not failure_count:
                failure_count += 1
                raise OSError(errno.ESTALE, 'synthetic')
            return read_text(path, *args, **kwargs)
        with patch.object(Path, 'read_text', flaky):
            self.assertEqual(self.tick(apply=False), 'READY_TO_ADMIT')
        self.assertEqual(failure_count, 1)
        self.assertEqual(self.calls, [])

    def test_child_host_guard_stops_before_any_payload(self):
        with patch.object(adm.socket, 'gethostname', return_value='dlc-other-master-0'), patch.object(adm.os, 'execv') as execv:
            with self.assertRaisesRegex(SystemExit, 'not the authorized host'):
                adm.worker_exec(self.hello['fingerprint'])
            execv.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
