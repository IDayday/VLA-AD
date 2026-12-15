"""Compile only the independent TRAIN-medoid commands through the native controller."""
import json
from pathlib import Path
import numpy as np
from tracking_geometry import activate_runtime, NativeExecution, SPEED_GRID, ACCEL_GRID, COARSE_STEPS
from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]
def compile_table():
    out=ROOT/'cache/clean-execution';out.mkdir(parents=True,exist_ok=True)
    activate_runtime('v2.2',out/'runtime')
    bank=np.load(ROOT/'cache/clean_bank/BANK.npz')['poses']
    sim=NativeExecution(bank,interval=.5)
    table=np.empty((len(SPEED_GRID),len(ACCEL_GRID),len(bank),8,3),np.float32)
    for i,v in enumerate(SPEED_GRID):
        for j,a in enumerate(ACCEL_GRID):table[i,j]=sim.run(float(v),float(a))[:,COARSE_STEPS]
    if not np.isfinite(table).all():raise ValueError('Nonfinite geometry')
    np.savez(out/'geometry.npz',poses=bank,tracked=table,speed=SPEED_GRID,accel=ACCEL_GRID)
    atomic_json(out/'complete.json',{'status':'PASS','shape':table.shape,'interval':.5,'vocabulary':'../clean_bank/BANK.npz'})
if __name__=='__main__':compile_table()
