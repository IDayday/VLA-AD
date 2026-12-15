from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
WORK3=ROOT/"work"
sys.path.insert(0,str(ROOT.parent/"code"))
from common import WORK as OLD, MAIN_SEED, SEEDS, read,write,original,atomic
from functools import lru_cache

@lru_cache(maxsize=32)
def case(token):
    assert len(token)==16 and token.isalnum()
    return read(WORK3/"cases"/f"{token}.json")
