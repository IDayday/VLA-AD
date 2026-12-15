"""Use the existing source-sequence scorer with this study's isolated output path."""

from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import source_sequence_score
from local_controls import ROOT, score


if __name__ == "__main__":
    if sys.argv[1] == "native":
        del sys.argv[1]
        source_sequence_score.R = ROOT
        source_sequence_score.main()
    else:
        execute = subprocess.run

        def launch(arguments, **kwargs):
            command = list(arguments)
            if len(command) > 2 and Path(command[2]).name == "source_sequence_score.py":
                command[2:3] = [str(Path(__file__).resolve()), "native"]
            return execute(command, **kwargs)

        with patch.object(subprocess, "run", launch):
            score("confirm", sys.argv[1])
