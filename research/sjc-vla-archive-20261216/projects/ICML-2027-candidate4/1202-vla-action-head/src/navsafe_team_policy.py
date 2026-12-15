"""Private NavSafe adapter for the unchanged historical IL policy or one plug-in callback."""
import os
from pathlib import Path

from navsafe.policy.registry import register_policy
from navsafe.policy.sensor.recogdrive import ReCogDriveAdapter
from navsafe.policy.sensor.vla_client import VLASubprocessClient


@register_policy('candidate4_team_policy')
class TeamReCogDriveAdapter(ReCogDriveAdapter):
    def __init__(self,checkpoint_path,**kwargs):
        if checkpoint_path not in ('il-base','callback'):
            raise ValueError('Only the original IL baseline and one project callback are admitted')
        super().__init__(checkpoint_path,**kwargs)

    def load_model(self):
        script=Path(__file__).resolve().with_name('navsafe_team_policy_server.py')
        python=(str(script.with_name('navsafe_candidate_python.sh')) if self.checkpoint_path=='callback'
                else os.environ['NAVSAFE_TEAM_VLA_PYTHON'])
        self.client=VLASubprocessClient(python,str(script),['--policy',self.checkpoint_path])
        self.model=self.client

    def prepare_input(self,images,ego_state,scenario_data,frame_id):
        if images.get('CAM_F0') is None:
            raise ValueError('The native front-camera input cannot be missing')
        data=super().prepare_input(images,ego_state,scenario_data,frame_id)
        scenario=scenario_data or {}
        meta=scenario.get('metadata') or {}
        ident=meta.get('scenario_id') or meta.get('real2sim_clip_id') or scenario.get('id')
        if not ident:
            raise ValueError('Need the actual scene token for native paired S0 noise')
        data.update(scenario=str(ident),frame=int(frame_id),seed=int(os.environ['NAVSAFE_EVAL_SEED']))
        return data
