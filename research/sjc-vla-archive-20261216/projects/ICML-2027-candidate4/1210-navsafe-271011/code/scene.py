"""Wire the 271011 actor to the frozen team PPU NavSafe evaluator."""
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXTERNAL = HERE.parents[1] / '1202-vla-action-head/src/edge_external'
sys.path.insert(0, str(EXTERNAL))
from navsafe.policy.sensor import vla_client
import navsafe_scene


class SingleHeadClient(vla_client.VLASubprocessClient):
    def __init__(self, python, script, args):
        if Path(script) != EXTERNAL / 'navsafe_policy_server.py':
            raise ValueError('Unexpected frozen NavSafe planner entry point')
        super().__init__(python, str(HERE / 'actor.py'), args)


if __name__ == '__main__':
    navsafe_scene.TASK = HERE.parent
    with patch.object(vla_client, 'VLASubprocessClient', SingleHeadClient):
        navsafe_scene.main()
