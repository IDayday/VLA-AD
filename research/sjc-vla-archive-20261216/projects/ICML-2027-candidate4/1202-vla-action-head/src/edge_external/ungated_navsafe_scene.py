"""Use the original real renderer with the already deployed isolated ungated actor."""

from pathlib import Path
from unittest.mock import patch

from navsafe.policy.sensor import vla_client

import navsafe_scene


class UngatedClient(vla_client.VLASubprocessClient):
    def __init__(self, python, script, args):
        entry = Path(__file__).resolve().parent
        if Path(script) != entry/'navsafe_policy_server.py':
            raise ValueError('Unexpected original closed-loop policy path')
        super().__init__(python, str(entry/'ungated_entry.py'), ['actor', 'navsafe', *args])


if __name__ == '__main__':
    with patch.object(vla_client, 'VLASubprocessClient', UngatedClient):
        navsafe_scene.main()
