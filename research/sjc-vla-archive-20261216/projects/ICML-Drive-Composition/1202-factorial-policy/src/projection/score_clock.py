"""Apply the frozen projection scorer to a separate prespecified bank of clock controls."""
from pathlib import Path
import sys
import score_main as scoring
from clock_policy import clock_bank
from method import bank as residual_bank

def candidates(a,b,twist):
    plans = clock_bank(a,b,twist)
    plans["low"] = residual_bank(a,b,twist)["low"]
    return plans

if __name__ == "__main__":
    scoring.ARMS = ("aa","bb","low","anchored","free_clock","uniform","constant_accel","posavg","retime")
    scoring.bank = candidates
    scoring.main()
