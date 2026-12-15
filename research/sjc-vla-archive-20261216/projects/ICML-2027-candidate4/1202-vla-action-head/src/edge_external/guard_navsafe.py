"""Preserve standard stderr routing for the previously frozen source-B NavSafe comparison."""

import subprocess
from types import SimpleNamespace

import extension_entry


if __name__ == '__main__':
    extension_entry.SimpleNamespace = lambda *, run: SimpleNamespace(run=run, STDOUT=subprocess.STDOUT)
    extension_entry.launch_navsafe()
