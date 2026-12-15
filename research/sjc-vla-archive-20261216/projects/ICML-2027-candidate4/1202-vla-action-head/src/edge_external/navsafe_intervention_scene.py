"""Record the original simulator's exact controls and the frozen one-replan branch."""

import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def actor():
    import actor_extension
    import navsafe_policy_server as policy_server
    from policy import G2

    def load(arm, **settings):
        edge = G2('expert', **settings)
        previous_model = sys.modules.pop('model', None)
        paths = sys.path[:]
        try:
            with patch.object(actor_extension, 'G2', lambda *args, **kwargs: edge):
                model = actor_extension.locked_actor(os.environ['EDGE_NAVSAFE_BRANCH_ACTOR_LOCK'], arm, **settings)
        finally:
            sys.path[:] = paths
            if previous_model is not None:
                sys.modules['model'] = previous_model
        original = model.predict

        def record(sample, timestamp, aux, seed, *, capture=False):
            model.head.predict.decision_time = timestamp
            return original(sample, timestamp, aux, seed, capture=capture)

        model.predict = record
        return model

    with patch.object(policy_server, 'ARMS', ('hard-behavior',)), patch.object(policy_server, 'G2', load):
        policy_server.main()


def scene():
    from navsafe.evaluation import reactivity_trace
    from navsafe.policy.sensor import vla_client
    import navsafe_scene

    class BranchClient(vla_client.VLASubprocessClient):
        def __init__(self, python, script, args):
            if Path(script) != Path(__file__).with_name('navsafe_policy_server.py'):
                raise ValueError('Unexpected underlying native policy subprocess')
            super().__init__(python, __file__, args)

    recorder = reactivity_trace.ReactivityTraceRecorder

    class NativeStepTrace(recorder):
        def record_step(self, **kwargs):
            super().record_step(**kwargs)
            evaluation = self.evaluator._epdms_results
            latest = evaluation[-1] if evaluation and evaluation[-1].get('frame') == kwargs['frame'] else None
            report = {'frame': kwargs['frame'], 'native_frame_metrics': reactivity_trace._jsonable(kwargs['frame_metrics']),
                      'native_epdms_observation': reactivity_trace._jsonable(latest)}
            path = Path(os.environ['EDGE_NAVSAFE_BRANCH_NATIVE_STEPS'])
            with path.open('a') as sink:
                sink.write(json.dumps(report, allow_nan=False, separators=(',', ':')) + '\n')

    native_module = navsafe_scene.runpy.run_module

    def record_module(name, **kwargs):
        if name != 'navsafe.cli.eval_entry':
            raise ValueError('The one-replan diagnostic only wraps the native evaluator entry point')
        sys.argv.extend(('--record-reactivity-trace', '--reactivity-group-id', os.environ['NAVSAFE_PPU_SCENE']))
        return native_module(name, **kwargs)

    with (patch.object(vla_client, 'VLASubprocessClient', BranchClient),
          patch.object(reactivity_trace, 'ReactivityTraceRecorder', NativeStepTrace),
          patch.object(navsafe_scene.runpy, 'run_module', record_module)):
        navsafe_scene.main()


if __name__ == '__main__':
    if sys.argv[1] == '--arm':
        actor()
    else:
        scene()
