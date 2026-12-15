"""Start the official causal actor process and report one extra support-distance field."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import traceback


ORIGINAL = Path(__file__).resolve().parents[2] / 'edge_hugsim'
sys.path.insert(0, str(ORIGINAL))
spec = spec_from_file_location('original_hug_causal_actor', ORIGINAL / 'actor.py')
official = module_from_spec(spec)
spec.loader.exec_module(official)


class ObserveSupport(official.LiveG2):
    def forward(self, step, rgb, info, seed):
        poses, trace = super().forward(step, rgb, info, seed)
        trace['source_support_distance'] = self.head.last_distance[0]
        return poses, trace


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fd', type=int, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--arm', required=True)
    a = p.parse_args()
    run = official.read(a.protocol)
    official.LiveG2 = ObserveSupport
    with Connection(a.fd) as pipe:
        try:
            official.serve(pipe, run['models'][a.arm], run['engineering'])
        except EOFError:
            pass
        except BaseException:
            pipe.send({'status': 'FAILED', 'error': traceback.format_exc()})
            raise
