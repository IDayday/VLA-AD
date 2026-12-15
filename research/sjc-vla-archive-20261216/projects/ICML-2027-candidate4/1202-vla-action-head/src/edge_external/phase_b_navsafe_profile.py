"""Instrument the existing B-phase physical NavSafe path without changing scene or action code."""

import json
from functools import wraps
from pathlib import Path
import resource
import sys
from time import perf_counter, time
from unittest.mock import patch

from navsafe.engine.registry import get_registry
from navsafe.policy.sensor import vla_client
from navsafe.render import ppu_experimental
from navsafe.env.navsafe_env import NavSafeEnv

import navsafe_scene
from phase_b_navsafe_scene import TransferClient

OUT = Path(sys.argv[2])
OUT.mkdir(exist_ok=True)
TRACE = OUT / 'performance.jsonl'
original = navsafe_scene.install_adapter


def cpu_s():
    info = resource.getrusage(resource.RUSAGE_SELF)
    return info.ru_utime + info.ru_stime


def instrument(instance, method, phase):
    prior = getattr(instance, method)

    @wraps(prior)
    def measure(self, *args, **kwargs):
        wall, cpu = perf_counter(), cpu_s()
        try:
            return prior(self, *args, **kwargs)
        finally:
            spend = perf_counter()-wall
            ran = cpu_s()-cpu
            frame = getattr(self, 'step', None) if phase.startswith('render_') else getattr(self, 'last_frame', None)
            if callable(frame):
                frame = None
            with TRACE.open('a') as target:
                target.write(json.dumps({'phase':phase,'wall_s':spend,'cpu_s':ran,
                                         'wall_end':time(),'frame':int(frame) if frame is not None else None})+'\n')
    setattr(instance, method, measure)


def setup(arm):
    original(arm)
    renderer = ppu_experimental.PPUExperimentalRenderer
    instrument(renderer, 'setup', 'render_setup')
    instrument(renderer, 'get_camera_images', 'render_five_cameras')
    policy = get_registry().lookup('policies','candidate4_edge_external')
    instrument(policy, 'load_model', 'model_start_ready')
    instrument(policy, 'prepare_input', 'write_camera_and_make_request')
    instrument(policy, 'run_inference', 'policy_request_and_trace')
    instrument(NavSafeEnv, 'step', 'native_environment_step')


if __name__ == '__main__':
    with patch.object(vla_client,'VLASubprocessClient',TransferClient), patch.object(navsafe_scene,'install_adapter',setup):
        navsafe_scene.main()
