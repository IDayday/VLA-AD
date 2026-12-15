"""Explicitly bind an authorized replacement after its fresh HELLO identity checks."""
from b19_common import *
import argparse
import subprocess
from b19_release_nodes_v1 import cloud, CLI, POOL

PAIR = ROOT / 'resources/replacement_nodes_v1'


def main(job):
    allowed = {row['job'] for row in read(PAIR / 'AUTHORIZATION_V1.json')['nodes']}
    assert job in allowed
    node = job + '-master-0'
    folder = POOL / 'nodes' / node
    hello_path, live_path = folder / 'HELLO.json', folder / 'LIVE.json'
    hello, live = read(hello_path), read(live_path)
    assert hello['instance_id'] == live['instance_id'] == job
    assert hello['node'] == live['node'] == node
    assert hello['session'] == live['session'] and hello['identity'] == live['identity']
    assert (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(live['time'])).total_seconds() < 120
    assert live['status'] in {'UNBOUND', 'READY_IDLE', 'COMPUTING'}
    assert not live.get('unresolved')
    old = read(ROOT / 'resources/NODE_AUTHORIZATION_V1.json')['nodes'][0]['HELLO']
    assert hello['shared_id'] == old['shared_id']
    assert not hello['test_mode'] and not old['test_mode']
    for key in ('python', 'gpu_names', 'devices', 'gpu_groups', 'labels'):
        assert hello[key] == old[key], ('environment_or_device_difference', key)
    assert len(hello['devices']) == 16 and hello['cpu_count'] >= 161 and hello['memory_gb'] >= 513
    state = cloud(job)
    assert state['Status'] in {'EnvPreparing', 'SanityChecking', 'Running'}
    assert state['JobMaxRunningTimeMinutes'] == 4320
    proof = PAIR / 'admissions' / job / 'BOUND_V1.json'
    binding_path = POOL / 'bindings' / (node + '.json')
    if binding_path.exists():
        binding = read(binding_path)
        assert binding['instance_id'] == job and binding['shared_id'] == hello['shared_id']
        assert binding.get('status') != 'RETIRED'
    else:
        subprocess.run([CLI, 'bind', '--job-id', job, '--node', node,
                        '--reserve-cpus', '1', '--reserve-mem-gb', '1'],
                       check=True, capture_output=True, text=True)
        binding = read(binding_path)
    assert binding['instance_id'] == job and binding['shared_id'] == hello['shared_id']
    row = dict(job=job, node=node, HELLO=hello, cloud=state, admission=str(proof))
    if not proof.exists():
        save(proof, dict(status='PASS_REPLACEMENT_IDENTITY_RESOURCES_AND_SHARED_POOL_BINDING',
            time=stamp(), job=job, node=node, HELLO=hello, LIVE_before_binding_snapshot=live,
            binding=ref(binding_path), cloud=state,
            hardware_and_task_environment_match_existing_accepted_pool=True,
            prior_actual16_science_scope_reused=True,
            not_a_claim_of_a_new_node_specific_16card_model_smoke=True,
            formal_tasks_still_require_existing_scientific_gates_and_content_checks=True,
            no_global_queue_control_or_worker_changes=True))
    inventory = PAIR / 'ACTIVE_NODES.json'
    rows = read(inventory)['nodes'] if inventory.exists() else []
    if not any(item['job'] == job for item in rows):
        rows.append(row)
        save(inventory, dict(status='CURRENT_EXPLICITLY_ADMITTED_REPLACEMENT_NODES',
            time=stamp(), nodes=rows, authorization=ref(PAIR / 'AUTHORIZATION_V1.json')), replace=True)
    print('B19_REPLACEMENT_BOUND ' + json.dumps(dict(job=job, node=node, proof=str(proof))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job')
    main(parser.parse_args().job)
