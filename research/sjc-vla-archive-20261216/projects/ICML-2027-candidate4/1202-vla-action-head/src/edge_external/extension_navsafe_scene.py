"""Use the original NavSafe scene runner with the isolated source-B actor."""
from pathlib import Path
from unittest.mock import patch

from navsafe.policy.sensor import vla_client

import navsafe_scene


class ExtensionClient(vla_client.VLASubprocessClient):
    def __init__(self, python, script, args):
        if Path(script) != Path(__file__).with_name('navsafe_policy_server.py'):
            raise ValueError('Unexpected native NavSafe policy path')
        super().__init__(python, str(Path(__file__).with_name('extension_actor.py')), args)


if __name__ == '__main__':
    with patch.object(vla_client, 'VLASubprocessClient', ExtensionClient):
        navsafe_scene.main()
