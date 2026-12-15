"""Load the v1-qualified pullback without experimental evaluator imports."""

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
    fixed = json.loads(Path(checkpoint_path).read_bytes())
    checked(fixed["implementation"])
    rule = fixed["readout"]
    if rule["score_columns"] != ["v1"] or rule["epsilon"] != .001 or rule["alpha"] not in (1/6, 1/4, 1/3):
        raise ValueError("Expected the exact qualified A with frozen human-reference numerical assets")
    actor = SharedForward(fixed["numeric_assets"])

    def predict(z, query, aux):
        return actor(z, query, aux, **rule)

    return predict
