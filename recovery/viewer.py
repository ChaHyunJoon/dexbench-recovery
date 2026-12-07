"""Optional live view of the head cameras (LIVE_VIEW=1).

The frames arrive once per predict call (every EXECUTION_STEPS sim steps, about
3.75 Hz at 8 steps), so the view updates at that rate. Only one shard is shown,
so frames from parallel episodes do not mix. OpenCV windows are driven from a
single background thread.
"""

from __future__ import annotations

import queue
import threading

import numpy as np


class LiveViewer:
    def __init__(self, title: str = "DexBench live (head cameras)") -> None:
        import cv2  # imported here so the server runs without OpenCV when LIVE_VIEW=0

        self._cv2 = cv2
        self.title = title
        self._frames: queue.Queue = queue.Queue(maxsize=2)
        threading.Thread(target=self._loop, daemon=True).start()

    def show(self, left: np.ndarray, right: np.ndarray, caption: str) -> None:
        frame = np.hstack([left, right])[:, :, ::-1].copy()  # RGB -> BGR for OpenCV
        self._cv2.putText(frame, caption, (12, 30), self._cv2.FONT_HERSHEY_SIMPLEX,
                          0.8, (0, 0, 255), 2, self._cv2.LINE_AA)
        try:
            self._frames.put_nowait(frame)
        except queue.Full:
            pass  # drop the frame rather than slow the policy down

    def _loop(self) -> None:
        cv2 = self._cv2
        while True:
            frame = self._frames.get()
            cv2.imshow(self.title, frame)
            cv2.waitKey(1)
