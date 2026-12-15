"""Distinguish a verified decision witness from an undefined simulator computation."""
import numpy as np
from request_action_invariance import check


def check_or_abstain(tracker,local,ids,scores,betas,block=64):
    def numerical(exc):
        return (isinstance(exc,(np.linalg.LinAlgError,FloatingPointError)) or
                isinstance(exc,RuntimeError) and "native rollout" in str(exc).lower())
    try:
        return check(tracker,local,ids,scores,betas,block)
    except (np.linalg.LinAlgError,FloatingPointError,RuntimeError) as exc:
        if not numerical(exc):raise
    # A failure in a hypothetical command can affect only some strengths.
    # Test each separately; unresolved numerical cases do not certify or refute.
    output={}
    for b in betas:
        try:
            output.update(check(tracker,local,ids,scores,(b,),block))
        except (np.linalg.LinAlgError,FloatingPointError,RuntimeError) as exc:
            if not numerical(exc):raise
            output[str(b)]={"certified":False,"margin":False,"witness":None,"old_commands_inspected":None,
                            "unresolved":type(exc).__name__,"reason":"native tracker undefined on a queried command"}
    return output
