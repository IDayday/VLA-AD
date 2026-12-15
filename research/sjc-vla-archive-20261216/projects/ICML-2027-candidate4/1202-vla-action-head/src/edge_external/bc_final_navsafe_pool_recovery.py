"""Normalize recorded path strings before running the original B native queues unchanged."""

from pathlib import Path
import sys
from unittest.mock import patch

import bc_final_navsafe as final

source_digest=final.digest


def hash_path(path):
    return source_digest(Path(path))


def run(args):
    with patch.multiple(final.native,ARM=final.NAME,ARMS=(final.NAME,),ADAPTER=final.ADAPTER,
                        NAV=final.HOME,NATIVE=final.HOME,LOCK=final.LOCK), patch.object(final,'digest',hash_path):
        final.launch(args)


if __name__=='__main__':
    run(sys.argv[1:])
