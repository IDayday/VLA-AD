"""Keep the real NavSafe simulator unchanged while selecting a frozen project actor."""

from pathlib import Path
from unittest.mock import patch

from navsafe.policy.sensor import vla_client

import navsafe_scene


class TransferClient(vla_client.VLASubprocessClient):
    def __init__(self, python, script, args):
        directory = Path(__file__).resolve().parent
        if Path(script) != directory / 'navsafe_policy_server.py':
            raise ValueError('Unexpected native policy entry')
        super().__init__(python, str(directory / 'registered_transfer_navsafe.py'), ['actor', *args])


if __name__ == '__main__':
    with patch.object(vla_client, 'VLASubprocessClient', TransferClient):
        navsafe_scene.main()
