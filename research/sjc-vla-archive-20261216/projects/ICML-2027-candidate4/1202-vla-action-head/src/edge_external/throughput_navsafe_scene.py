"""Add full camera and policy traces to the unchanged NavSafe evaluation."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def actor():
    import navsafe_policy_server as server

    class TracedActor(server.G2):
        def predict(self, sample, timestamp, aux, seed, *, capture=False):
            return super().predict(sample, timestamp, aux, seed, capture=True)

    selected = sys.argv[sys.argv.index('--arm') + 1]
    if selected in server.ARMS:
        with patch.object(server, 'G2', TracedActor):
            server.main()
        return

    from local_c4_entry import ARMS, actor as local_actor

    if selected not in ARMS:
        raise ValueError(f'Unexpected timed NavSafe readout: {selected}')
    native_main = server.main

    def instrumented_main():
        factory = server.G2

        def build(*args, **kwargs):
            model = factory(*args, **kwargs)
            predict = model.predict

            def traced(sample, timestamp, aux, seed, *, capture=False):
                return predict(sample, timestamp, aux, seed, capture=True)

            model.predict = traced
            return model

        with patch.object(server, 'G2', build):
            native_main()

    with patch.object(server, 'main', instrumented_main):
        local_actor('navsafe', sys.argv[1:])


def scene():
    import numpy as np
    from navsafe.policy.sensor import vla_client
    from navsafe.render import ppu_experimental
    import navsafe_scene

    class TracedClient(vla_client.VLASubprocessClient):
        def __init__(self, python, script, args):
            if Path(script) != Path(__file__).with_name('navsafe_policy_server.py'):
                raise ValueError('Unexpected frozen NavSafe actor entry point')
            super().__init__(python, __file__, args)

    native_install = navsafe_scene.install_adapter

    def install(arm):
        native_install(arm)
        native_renderer = ppu_experimental.PPUExperimentalRenderer

        class TracedRenderer(native_renderer):
            def get_camera_images(self, ego_state, cam_configs, agent_states=None):
                new_step = self.last_step != self.step
                frames = super().get_camera_images(ego_state, cam_configs, agent_states)
                if new_step:
                    hashes = {camera: sha256(np.ascontiguousarray(frame)).hexdigest() for camera, frame in frames.items()}
                    with Path(os.environ['EDGE_NAVSAFE_THROUGHPUT_CAMERA_TRACE']).open('a') as target:
                        target.write(json.dumps({'step': self.step, 'bgr_sha256': hashes}, sort_keys=True) + '\n')
                return frames

        ppu_experimental.PPUExperimentalRenderer = TracedRenderer

    with patch.object(vla_client, 'VLASubprocessClient', TracedClient), patch.object(navsafe_scene, 'install_adapter', install):
        navsafe_scene.main()


if __name__ == '__main__':
    if sys.argv[1] == '--arm':
        actor()
    else:
        scene()
