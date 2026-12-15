"""Place the campaign's admission marker on a verified public worker."""
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, '/mnt/workspace/compute-pool')
from poollib.common import atomic, process_identity, read, stamp

MARKER = Path('/dev/shm/wm2-p3-navsafe-no-h51-20261214')
EXCLUDED = {'dlch51tsb9i3j45f', 'dlc1cnpg5nenooj4'}


def main(job):
    if job in EXCLUDED:
        raise ValueError('This node is excluded from the campaign')
    pool = Path('/mnt/workspace/compute-pool/pools/main')
    node = job + '-master-0'
    hello = read(pool / 'nodes' / node / 'HELLO.json')
    binding = read(pool / 'bindings' / (node + '.json'))
    here = process_identity(os.getpid())
    if socket.gethostname() != node or hello['instance_id'] != job:
        raise ValueError('Wrong node')
    if binding['status'] != 'BOUND' or binding['fingerprint'] != hello['fingerprint']:
        raise ValueError('The node has no matching binding')
    for field in ('boot', 'pid_namespace'):
        if here[field] != hello['identity'][field]:
            raise ValueError('Different worker boot or namespace')
    if len(hello['devices']) != 16 or hello['cpu_count'] < 81 or hello['memory_gb'] < 1025:
        raise ValueError('Node does not have the required capacity')
    atomic(MARKER, dict(node=node, job=job, boot=here['boot'], time=stamp()))
    print('CAMPAIGN_ADMITTED', node)


if __name__ == '__main__':
    main(sys.argv[1])
