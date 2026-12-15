"""Load a fixed v2-only readout using the released common human-BC numerical forward."""

import json
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parents[2]
for source in (TASK / "src/edge_target_explore", TASK / "delivery/edge-g2-ab-human"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from navhard_selector_actor import checked
from run_shared import SharedForward


def load_policy(checkpoint_path, device=None):
    frozen = json.loads(Path(checkpoint_path).read_bytes())
    checked(frozen["implementation"])
    readout = frozen["readout"]
    if readout["score_columns"] != ["v2"] or readout["epsilon"] != .004 or readout["alpha"] not in (0., 1/6, 1/3):
        raise ValueError("Expected the signed .004 v2-only shared human BC readout")
    common = SharedForward(frozen["numeric_assets"])

    def predict(z, query, aux):
        return common(z, query, aux, **readout)

    return predict
