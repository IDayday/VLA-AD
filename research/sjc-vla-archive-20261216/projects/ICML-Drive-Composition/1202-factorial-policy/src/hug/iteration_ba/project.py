"""Use the original BA submission function in the fixed-iteration controller sensitivity."""
import importlib.util
from pathlib import Path
import numpy as np

original=Path(__file__).resolve().parents[1]/"actions.py"
spec=importlib.util.spec_from_file_location("original_factorial_submission",original)
actions=importlib.util.module_from_spec(spec)
spec.loader.exec_module(actions)


def twist(scene):
    velocity=np.asarray(scene.ego_velocity,dtype=float)
    gap=float(scene.history[-1,2]-scene.history[-2,2])
    return np.array([velocity[0],velocity[1],np.arctan2(np.sin(gap),np.cos(gap))/.1])


def submitted(il,rl,current_twist,arm):
    if arm!="ba":
        raise ValueError(arm)
    control,_=actions.submitted(il,rl,"ba")
    return control
