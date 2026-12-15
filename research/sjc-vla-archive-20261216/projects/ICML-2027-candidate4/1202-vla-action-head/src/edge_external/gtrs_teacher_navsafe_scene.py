"""Run the source-trained G2 actor inside the original NavSafe renderer."""

from pathlib import Path
from unittest.mock import patch

from navsafe.policy.sensor import vla_client

import navsafe_scene


class ReferenceClient(vla_client.VLASubprocessClient):
    def __init__(self, python, script, args):
        directory = Path(__file__).resolve().parent
        if Path(script) != directory / 'navsafe_policy_server.py':
            raise ValueError('Unexpected original NavSafe actor launcher')
        super().__init__(python, str(directory / 'gtrs_teacher_navsafe.py'), ['actor', *args])


if __name__ == '__main__':
    with patch.object(vla_client, 'VLASubprocessClient', ReferenceClient):
        navsafe_scene.main()
