"""Run the same native v1 scorer in the remaining 15 CPU cores."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import human_a_narrow_margin as study
from bc_expand import bind


def limited_native(split,protocol,target,forecasts):
    if (split,protocol)!=('TEST','v1'):
        raise ValueError('This scorer allocation belongs to the full narrow-margin NAVTEST v1 only')
    if target.is_dir():
        return
    with TemporaryDirectory(dir=target.parent) as scratch:
        output=Path(scratch)/'native'
        cmd=[sys.executable,'-Bu','src/score_policies.py','--protocol',protocol,'--split',split,
             '--workers','13','--verify-scenes','16','--output',str(output)]
        for label,signed in forecasts.items():
            path=study.TASK/signed['path']
            if bind(path)!=signed:
                raise ValueError('The reduced CPU allocation requires the original signed physical commands')
            cmd+=['--predictions',f'{label}={path}']
        subprocess.run(cmd,cwd=study.TASK,check=True)
        output.rename(target)


if __name__=='__main__':
    with patch.object(study,'score_paths',limited_native):
        study.score()
