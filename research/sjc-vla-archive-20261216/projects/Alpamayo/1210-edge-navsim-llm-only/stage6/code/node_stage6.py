"""Reuse the tested three-Pod rendezvous with the stage-six launcher."""
from pathlib import Path
import node_entry

node_entry.STAGE = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    node_entry.main()
