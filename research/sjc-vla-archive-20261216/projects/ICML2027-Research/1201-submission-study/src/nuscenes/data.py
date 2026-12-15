"""Shared read-only nuScenes tables, time conventions, and board locations."""

import hashlib
import json
from pathlib import Path

import numpy as np


PACKAGE = Path(__file__).resolve().parents[2]
RAW = Path("/mnt/data/nuscene")
TABLE = RAW / "v1.0-trainval"
INPUT = PACKAGE / "inputs/nuscenes"
OUTPUT = PACKAGE / "results/nuscenes"
VIEWS = {"CAM_F0": "CAM_FRONT", "CAM_L0": "CAM_FRONT_LEFT", "CAM_R0": "CAM_FRONT_RIGHT"}
SLOTS = (-1500000, -1000000, -500000, 0)


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != data:
        raise RuntimeError(f"Existing immutable output differs: {path}")
    path.write_text(data)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(*args):
    return hashlib.sha256("|".join(("nuscenes-natural-20261201-v1", *map(str, args))).encode()).hexdigest()


def yaw(q):
    w, x, y, z = np.asarray(q).T
    return np.arctan2(2 * (w*z + x*y), 1-2*(y*y+z*z))


def can(scene, kind):
    return read(RAW / "can_bus" / f"{scene}_{kind}.json")


def route_command(route, point, heading):
    path = np.asarray(route, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 3:
        raise ValueError("empty route")
    segments = np.diff(path, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    valid = lengths > 1e-6
    starts, edges, lens = path[:-1][valid], segments[valid], lengths[valid]
    unit = edges / lens[:,None]
    fraction = np.clip(np.sum((point - starts)*unit,axis=1),0,lens)
    feet = starts + unit * fraction[:,None]
    distances = np.linalg.norm(feet-point,axis=1)
    tangents = np.arctan2(unit[:,1], unit[:,0])
    deviation = np.abs(np.angle(np.exp(1j*(tangents-heading))))
    eligible = (deviation < np.pi/3) & (distances < 5)
    if not eligible.any():
        raise ValueError("route not aligned")
    index = np.argmin(np.where(eligible, distances + .15*deviation, np.inf))
    arc = np.r_[0.,np.cumsum(lens)]
    target = arc[index] + fraction[index] + 30
    if target > arc[-1]:
        raise ValueError("route ends before lookahead")
    end = min(len(edges)-1, np.searchsorted(arc, target, side="right")-1)
    delta = float(np.angle(np.exp(1j*(tangents[end]-heading))))
    command = "left" if delta > np.deg2rad(22.5) else "right" if delta < -np.deg2rad(22.5) else "straight"
    return {"command":command,"distance_to_route_m":float(distances[index]),"lookahead_m":30,
            "heading_change_rad":delta, "source":"nuScenes CAN bus predefined route"}


def objects(path):
    """Stream top-level JSON objects. nuScenes v1.0 JSONs have a fixed delimiter."""
    delimiter = b"\n},\n{"
    with path.open("rb") as stream:
        if stream.read(3) != b"[\n{":
            raise ValueError(f"Unrecognized nuScenes table header in {path}")
        pending = b""
        while chunk := stream.read(4 << 20):
            pieces = (pending + chunk).split(delimiter)
            for piece in pieces[:-1]:
                yield b"{" + piece + b"\n}"
            pending = pieces[-1]
        end = pending.rstrip()
        if not end.endswith(b"}\n]"):
            raise ValueError(f"Unrecognized nuScenes table trailer in {path}")
        yield b"{" + end[:-2]
