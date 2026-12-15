"""Run the unchanged NAVSIM scorer with the current task's output and cache root."""
from pathlib import Path
import sys

home=Path(__file__).resolve().parents[1]
original=home.parent/"1202-vla-action-head"
sys.path.insert(0,str(original/"src"))
import score_policies
score_policies.native.TASK=home
score_policies.main()
