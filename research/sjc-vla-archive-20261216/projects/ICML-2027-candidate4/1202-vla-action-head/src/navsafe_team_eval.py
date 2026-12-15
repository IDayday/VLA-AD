"""Load the private experimental PPU NavSafe engine and optional project policy hook."""
import os
from pathlib import Path
import runpy

import navsafe


def main():
    engine=Path(os.environ['NAVSAFE_TEAM_ENGINE']).resolve()
    if not Path(navsafe.__file__).resolve().is_relative_to(engine):
        raise RuntimeError('NavSafe engine import leaked outside candidate4 private copy')
    runpy.run_module('navsafe.cli.eval_entry',run_name='__main__')


if __name__=='__main__':
    main()
