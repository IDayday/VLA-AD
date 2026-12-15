"""Reuse the frozen evaluator on the separate experimental input population."""
import sys
import evaluate
from cohorts import TASK
phase=sys.argv.pop(1)
evaluate.TASK=TASK/'work'/phase
evaluate.main()
