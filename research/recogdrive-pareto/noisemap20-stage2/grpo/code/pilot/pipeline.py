"""Four independent CPU workers. Preload only immutable inputs for the next four rows."""
import lzma
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
import torch
from pilot_data import TOKENS
from preflight import replay
from cache8 import _relative, _passed
from maneuvers import classify


def init():
    global raw, counter, fast
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    replay.init()
    raw = None
    counter = 0
    fast = True


def prefetch(row):
    global raw
    assert raw is None
    token = row["token"]
    raw = (
        token,
        lzma.decompress(replay.retry(lambda: replay.metric(row).read_bytes())),
    )
    return token


def scored(token, p):
    global raw, counter, fast
    assert raw[0] == token and not torch.cuda.is_initialized()
    _, buf = raw
    raw = None
    counter += 1
    paired = counter <= 2 or counter % 256 == 0
    if fast:
        try:
            with patch.object(
                replay.PDMDrivableMap, "points_in_polygons", replay.nearby
            ):
                m, w, c = replay.sim(buf, p, True)
            if paired:
                base, tracked, _ = replay.sim(buf, p, False)
                if not (np.array_equal(base, m) and np.array_equal(tracked, w)):
                    raise ValueError("reference mismatch")
        except Exception:
            fast = False
    if not fast:
        m, w, c = replay.sim(buf, p, False)
    assert m.shape == (16, 7) and np.isfinite(m).all()
    ego = c.ego_state.rear_axle
    y = classify(_relative(w, [ego.x, ego.y, ego.heading]))
    s = np.column_stack([m, _passed(m), y])
    return token, s, int(paired and fast), int(not fast)


class Pipeline:
    def __init__(self, reader, rows):
        assert not torch.cuda.is_initialized()
        self.reader = reader
        self.rows = rows
        self.workers = [
            ProcessPoolExecutor(1, mp_context=mp.get_context("fork"), initializer=init)
            for _ in range(4)
        ]
        assert all(
            job.result() == 42
            for job in [worker.submit(int, 42) for worker in self.workers]
        )
        self.io = ThreadPoolExecutor(2)
        self.ready = None
        self.paired = 0
        self.fallback = 0

    def start(self, i):
        assert self.ready is None
        sub = self.reader.order[i : i + 4]
        assert len(sub) == 4
        rows = [self.rows[j] for j in sub]
        assert [r["token"] for r in rows] == TOKENS[sub].tolist()
        pending = [
            w.submit(prefetch, dict(token=r["token"], log=r["log"]))
            for w, r in zip(self.workers, rows)
        ]
        batches = [self.io.submit(self.reader.read, j) for j in (i, i + 2)]
        self.ready = (i, TOKENS[sub].tolist(), pending, batches)

    def take(self, i):
        if self.ready is None:
            self.start(i)
        j, tasks, pending, features = self.ready
        self.ready = None
        assert i == j
        return tasks, pending, features

    def post(self, k, output, tokens, pending):
        p = output.detach().cpu().numpy()
        return [
            self.workers[j].submit(scored, tokens[j], p[j - k]) for j in range(k, k + 2)
        ]

    def join(self, pending, futures, tokens):
        ans = []
        for token, pre, post in zip(tokens, pending, futures):
            t, s, ok, bad = post.result(timeout=180)
            assert t == token == pre.result(timeout=180)
            self.paired += ok
            self.fallback += bad
            ans.append(s)
        return torch.from_numpy(np.stack(ans)).float().cuda()

    def close(self):
        self.io.shutdown(wait=True)
        for w in self.workers:
            w.shutdown(wait=True)
