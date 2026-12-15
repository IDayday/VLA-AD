"""Create a job-specific, container-local marker after verifying the existing project binding."""
from pathlib import Path
import sys

from node import JOBS, MARKER, identity


def main(expected):
    if expected not in JOBS or identity() != expected or MARKER.read_text().strip() != expected:
        raise ValueError('Worker does not match the requested and already admitted cloud job')
    tag = Path(str(MARKER)+'-'+expected)
    if tag.exists() and tag.read_text().strip() != expected:
        raise ValueError('The node-local identity marker conflicts with this job')
    tag.write_text(expected+'\n')
    print(str(tag), expected)


if __name__ == '__main__':
    main(sys.argv[1])
