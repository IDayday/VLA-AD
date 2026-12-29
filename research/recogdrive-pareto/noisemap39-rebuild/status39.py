"""Small status I/O for CPFS readers and continuously waiting controllers."""
import errno
import json
import time

from review39 import atomic


def read_json(path):
    # Cross-node rename can leave a cached directory entry temporarily stale.
    # Re-open this one requested status, without any directory/file audit.
    for attempt in range(6):
        try:
            return json.loads(path.read_text())
        except OSError as error:
            if error.errno != errno.ESTALE or attempt == 5:
                raise
            time.sleep(min(.1 * 2 ** attempt, 1.))


class Status:
    """Publish state transitions, without renaming an unchanged file every poll."""
    def __init__(self, path):
        self.path, self.previous = path, None

    def __call__(self, value):
        if value != self.previous:
            atomic(self.path, value)
            self.previous = value
