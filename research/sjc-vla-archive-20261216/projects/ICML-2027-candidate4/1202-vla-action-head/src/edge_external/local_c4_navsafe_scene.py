"""Connect the original NavSafe scene renderer to its local-consensus actor."""

import sys
from pathlib import Path
from unittest.mock import patch

from navsafe.policy.sensor import vla_client

import navsafe_scene


class LocalClient(vla_client.VLASubprocessClient):
    def __init__(self, python, script, args):
        if Path(script) != Path(__file__).with_name('navsafe_policy_server.py'):
            raise ValueError('Unexpected native NavSafe driver path')
        super().__init__(python, str(Path(__file__).with_name('local_c4_entry.py')), ['actor', 'navsafe', *args])


if __name__ == '__main__':
    with patch.object(vla_client, 'VLASubprocessClient', LocalClient):
        navsafe_scene.main()
