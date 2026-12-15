"""Register two policy arms while retaining the official NavSafe sensor adapter."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np

from navsafe.policy.registry import register_policy
from navsafe.policy.sensor.recogdrive import ReCogDriveAdapter
from navsafe.policy.sensor.vla_client import VLASubprocessClient
from zero_navsafe_protocol import SEEDS, TASK, local


class MatchedReCogDrive(ReCogDriveAdapter):
    policy: str

    def load_model(self):
        seed=int(os.environ['ZERO_NAVSAFE_SEED'])
        if seed not in SEEDS:
            raise ValueError('NavSafe v0.2 seed invalid')
        trace=local(os.environ['ZERO_NAVSAFE_ACTOR_TRACE'])
        self._trace=trace
        self._frame_index=None
        self.client=VLASubprocessClient(os.environ['ZERO_NAVSAFE_ACTOR_PYTHON'],str(TASK/'src/zero_navsafe_actor.py'),
            ['serve','--plan',str(self.checkpoint_path),'--policy',self.policy,'--seed',str(seed),'--runtime',
             str(local(os.environ['ZERO_NAVSAFE_ACTOR_RUNTIME']))])
        self.model=self.client

    def prepare_input(self,images,ego_state,scenario_data,frame_id):
        image=images.get('CAM_F0')
        if image is None or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:
            raise ValueError('Official NavSafe CAM_F0 is absent or invalid')
        # Enforce the observation-only boundary, even if the evaluator passes
        # richer scenario context to the public adapter interface.
        observed={key:ego_state[key] for key in ('position','heading','velocity','acceleration','command') if key in ego_state}
        self._frame_index=int(frame_id)
        return super().prepare_input({'CAM_F0':image},observed,{},frame_id)

    def run_inference(self,model_input):
        result=super().run_inference(model_input)
        prepared=np.load(model_input['image_npy'],allow_pickle=False)
        record={'frame':self._frame_index,'policy':self.policy,'seed':int(os.environ['ZERO_NAVSAFE_SEED']),
                'image_sha256':hashlib.sha256(prepared.tobytes()).hexdigest(),
                'history_sha256':hashlib.sha256(np.array(model_input['history'],dtype=np.float64).tobytes()).hexdigest(),
                'status_sha256':hashlib.sha256(np.array(model_input['status'],dtype=np.float64).tobytes()).hexdigest(),
                **result}
        with self._trace.open('a') as stream:
            stream.write(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n')
        return result


@register_policy('zero_recogdrive_il')
class FrozenIL(MatchedReCogDrive):
    policy='il_base'


@register_policy('zero_recogdrive_action')
class FrozenActionHead(MatchedReCogDrive):
    policy='action_head'


if __name__=='__main__':
    # The published wrapper invokes exactly this module after choosing renderer,
    # controller, edit resolver and scoring arguments. Keep its CLI and engine.
    runpy.run_module('navsafe.cli.eval_entry',run_name='__main__')
