"""Run the accepted v1/v2 scorer against LoopVLA's own results and caches."""
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
source = root.parents[1] / "Alpamayo/1127-batch4-edge-navsim-posttraining"
sys.path.insert(0, str(source / "selection/code"))
import score_stream

score_stream.SEL = Path(os.environ.get("LOOP_SCORE_INPUTS", root / "work/eval-data"))
score_stream.main()
