"""Independent 16-key extension for deterministic-route 64-draw evaluation only."""
import sys
from pathlib import Path
import os
import table_extra as table

table.KEYS = list(range(715248, 715264))
table.ROOT = Path(os.environ["NEW"]) / "extension"
# Keep the generator and scoring checks locked to the wider file format.
if sys.argv[1] == "score":
    table.score("D0", 16)
else:
    table.table("D0", int(sys.argv[1]), int(sys.argv[2]))
