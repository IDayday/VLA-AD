"""Retry transient I/O only; no artifact checks or historical procedures."""
import errno
import time


def retry_io(call):
    for attempt in range(6):
        try:
            return call()
        except OSError as exc:
            if exc.errno not in (errno.ESTALE,errno.EIO,errno.ETIMEDOUT,errno.EAGAIN) or attempt==5:
                raise
            time.sleep(.3*(attempt+1))
