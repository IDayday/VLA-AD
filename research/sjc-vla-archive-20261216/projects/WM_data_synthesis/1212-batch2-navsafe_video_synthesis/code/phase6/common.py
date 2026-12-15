"""Bind the existing Phase 5 trainer and evaluator to the second training dataset."""
import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location("phase5_common",Path(__file__).resolve().parents[1]/"phase5/common.py")
phase5=importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase5)

TASK=phase5.TASK
BASE=phase5.BASE
E4_TASK=phase5.E4_TASK
EPOCHS=phase5.EPOCHS
POOL=phase5.POOL
NAVSAFE=phase5.NAVSAFE
DRIVER=phase5.DRIVER
DRIVER_PY=phase5.DRIVER_PY
read=phase5.read
write=phase5.write
digest=phase5.digest
progress=phase5.progress

WORK=TASK/"work/phase6/fit"
REC=TASK/"records/phase6/fit"
GROUP="wm2-p6-e4-lora"
DATA=REC/"data.json"
STEPS=read(DATA)["steps_per_epoch"] if DATA.is_file() else None

