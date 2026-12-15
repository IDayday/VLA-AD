"""Attach the frozen policy while keeping the renderer and LQR unchanged."""
import sys
from pathlib import Path
from unittest.mock import patch

original=Path(__file__).resolve().parents[2]/"1202-vla-action-head/src/edge_external"
sys.path.insert(0,str(original))
from navsafe.policy.sensor import vla_client
import navsafe_scene


class ScaleClient(vla_client.VLASubprocessClient):
    def __init__(self, python, script, args):
        if Path(script)!=original/"navsafe_policy_server.py":
            raise ValueError("Unexpected native planner adapter")
        super().__init__(python, str(Path(__file__).with_name("navsafe_eval.py")), ["actor",*args])


if __name__=="__main__":
    navsafe_scene.TASK=Path(__file__).resolve().parents[1]
    with patch.object(vla_client,"VLASubprocessClient",ScaleClient):
        navsafe_scene.main()
