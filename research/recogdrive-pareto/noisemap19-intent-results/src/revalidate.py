"""Original scorer with full road geometry, independently of the batched shortcut."""

import recheck as rc
from common19 import *

for tag in sys.argv[1:]:
    part = {
        "pilotpairs": "pilot",
        "check": "pilot",
        "dictionary": "fit",
        "visual": "fit",
        "reference": "cal",
    }.get(tag, "eval")
    rr = samples[part] if tag != "a_base" else get(W / "acohort.json")["all"]
    if tag in ("fresh", "fresh16"):
        a = get(W / "acohort.json")
        rr = a["pilot"] + a["cal"] + a["eval"]
    rc.rows = lambda extra: rr
    rc.main([tag])
