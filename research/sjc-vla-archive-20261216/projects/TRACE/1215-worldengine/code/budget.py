"""The train limit applies only to reconstruction archives, not train configs or PKLs."""
import time
from catalog import ROOT

MAX_BPS = 21_000_000
TRAIN_DIR='data/sim_engine/assets/navtrain/assets/'
def train(r):
    return r['path'].startswith(TRAIN_DIR+'part') and r['path'].endswith('.tar.gz')
def baseline(is_training):
    main=int((ROOT/'work/limit-bps').read_text())
    low=int((ROOT/'work/train-limit-bps').read_text())
    if not 0<main<=MAX_BPS or not 0<low<=MAX_BPS:
        raise ValueError('invalid WorldEngine rate budget')
    return min(main,low) if is_training else main

def ceiling(is_training, now=None):
    standard=baseline(is_training)
    schedule=ROOT/'work/rate-schedule'
    if schedule.is_file():
        switch_at, after_bps=map(int,schedule.read_text().split())
        if switch_at<=0 or not 0<after_bps<=MAX_BPS:
            raise ValueError('invalid scheduled WorldEngine rate')
        if (time.time() if now is None else now)>=switch_at:
            standard=min(standard,after_bps)
    override=ROOT/'work/temporary-limit-bps'
    if not override.exists():return standard
    transient=int(override.read_text())
    if not 0<transient<=MAX_BPS:raise ValueError('invalid temporary limit')
    return min(standard,transient)
