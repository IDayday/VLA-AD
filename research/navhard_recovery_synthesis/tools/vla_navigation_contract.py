"""Applicability of the unchanged public ChainFlow VLM prompt.

NAVSIM docs/agents.md defines the fourth one-hot command as unknown and allows
filtering it during training. The public prompt indexes only three strings;
an active fourth entry raises IndexError. Preserve native supported prompts,
never silently map unknown to straight, and record excluded states explicitly.
"""
import numpy as np


def require_public_prompt_navigation(frames):
    assert len(frames) == 4
    command = np.asarray(frames[-1]['driving_command'])
    assert command.shape == (4,) and np.isfinite(command).all()
    assert np.isin(command, [0,1]).all() and command.sum() <= 1
    assert command[3] == 0, 'Unchanged public VLM prompt cannot index active fourth UNKNOWN navigation; exclude explicitly, never relabel as straight'
    return command.tolist()
