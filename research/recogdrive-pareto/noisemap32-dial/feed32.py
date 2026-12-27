"""Training order and cached inputs. All indices are original global rows."""
import os
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
from io32 import retry_io
from runtime32 import settings

_readers = None
_reader_lock = threading.Lock()


@lru_cache(None)
def feature_tokens():
    return np.load(Path(os.environ["NAV8"])/"tokens.npy",mmap_mode="r")


def read_feature(row):
    import torch
    token = str(feature_tokens()[int(row)])
    source = Path(os.environ["TRAIN_FEATURES"])
    return retry_io(lambda: torch.load(source/token[:2]/(token+".pt"),
                                      map_location="cpu",weights_only=True))["features"]


def feature_readers():
    global _readers
    with _reader_lock:
        if _readers is None:
            _readers = ThreadPoolExecutor(int(settings().get("feature_read_threads",1)))
    return _readers


@lru_cache(None)
def design(name):
    return np.load(Path(os.environ["P1"])/"design"/(name+".npy"), mmap_mode="r")


@lru_cache(None)
def features():
    root = Path(os.environ["FEATURE_LOCAL"])
    return (np.memmap(root/"vision.dat", mode="r", dtype=np.uint16, shape=(103288,2800,1536)),
            np.memmap(root/"small.dat", mode="r", dtype=np.float32, shape=(103288,24)))


def batch_input(rows):
    import torch
    if os.environ.get("FEATURE_FORMAT") == "token":
        records = list(feature_readers().map(read_feature,rows))
        names = ("last_hidden_state", "history_trajectory", "high_command_one_hot", "status_feature")
        result = {name: torch.stack([r[name] for r in records]) for name in names}
        result["valid_len"] = torch.full((len(records),), result["last_hidden_state"].shape[1], dtype=torch.long)
        return result
    vision, small = features()
    rows = np.asarray(rows, dtype=np.int64)
    hidden = torch.from_numpy(vision[rows].view(np.int16)).view(torch.bfloat16)
    state = torch.from_numpy(small[rows])
    return dict(last_hidden_state=hidden, history_trajectory=state[:, :12].reshape(-1,4,3),
                high_command_one_hot=state[:,12:16], status_feature=state[:,16:],
                valid_len=torch.full((len(rows),),2800,dtype=torch.long))


def gpu(x):
    return {k: (v.cuda() if k == "valid_len" else v.cuda().float()) for k,v in x.items()}


def sample_input(row):
    return gpu(batch_input([int(row)]))


class Plan:
    def __init__(self, seed, rows=None):
        self.seed = seed
        self.rows = np.flatnonzero(design("split")==0) if rows is None else np.asarray(rows)
        self.per_epoch = (len(self.rows)+63)//64
        self.steps = 20*self.per_epoch
        self.extra = self.per_epoch*64-len(self.rows)
        self.rotation = np.random.default_rng([seed,28]).permutation(self.rows)
        self.base = int(np.random.default_rng([seed,29]).integers(0,2**62,dtype=np.int64))

    def epoch(self, epoch):
        rng = np.random.default_rng(self.seed if not epoch else [self.seed,epoch,30])
        order = rng.permutation(self.rows)
        if self.extra:
            pad = self.rotation[(epoch*self.extra+np.arange(self.extra))%len(order)]
            repeated = np.isin(order,pad)
            tail = len(order)-(64-self.extra)
            late = np.flatnonzero(repeated[tail:])+tail
            early = np.flatnonzero(~repeated[:tail])[:len(late)]
            order[late],order[early] = order[early],order[late]
            order = np.concatenate((order,pad))
        return order.reshape(-1,64)

    def batches(self, rank, world, start):
        if world not in (1,2,4,8,16):
            raise ValueError("Use 1/2/4/8/16 devices per job")
        n = 64//world
        for epoch in range(start//self.per_epoch,20):
            for j,row in enumerate(self.epoch(epoch)):
                step = epoch*self.per_epoch+j
                if step >= start:
                    k = self.base+step*64+rank*n
                    yield step,row[rank*n:(rank+1)*n].copy(),np.arange(k,k+n,dtype=np.int64)

