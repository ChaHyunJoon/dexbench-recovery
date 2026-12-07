"""Which recovery routine to run for which failure.

`attempt` counts the recoveries already tried in this episode for the same
failure, so a second occurrence can escalate to a stronger routine.
"""

from __future__ import annotations

import numpy as np

from recovery.detector import Detection, Failure
from recovery.routines import Retreat, Routine, Sequence, Settle, WristWiggle


def choose(detection: Detection, history: list[np.ndarray], attempt: int) -> Routine:
    if detection.failure is Failure.JAMMED:
        if attempt == 0:
            return Sequence(Settle(1), WristWiggle(detection.arm))
        return Sequence(Settle(1), Retreat(history))
    if detection.failure is Failure.GRASP_CHANGE:
        return Sequence(Settle(1), Retreat(history))
    if detection.failure is Failure.STUCK:
        return Sequence(WristWiggle(detection.arm), Retreat(history))
    return Settle(1)
