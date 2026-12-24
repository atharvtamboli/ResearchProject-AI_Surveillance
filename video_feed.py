"""Bounded in-memory store of the most recent preview JPEG per camera."""

from threading import Condition
from time import monotonic


class VideoFeed:
    max_age = 5.0

    def __init__(self):
        self._condition = Condition()
        self._frames = {}
        self._sequence = 0

    def publish(self, camera_id, jpeg):
        with self._condition:
            self._sequence += 1
            self._frames[camera_id] = (self._sequence, monotonic(), jpeg)
            self._condition.notify_all()

    def is_live(self, camera_id):
        with self._condition:
            frame = self._frames.get(camera_id)
            return frame is not None and monotonic() - frame[1] < self.max_age

    def stream(self, camera_id):
        last = 0
        while True:
            with self._condition:
                def ready():
                    frame = self._frames.get(camera_id)
                    return frame and frame[0] != last and monotonic() - frame[1] < self.max_age

                if not self._condition.wait_for(ready, timeout=self.max_age):
                    return
                last, _, jpeg = self._frames[camera_id]
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpeg)).encode("ascii") + b"\r\n\r\n" + jpeg + b"\r\n")
