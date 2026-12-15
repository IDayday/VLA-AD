"""Isolated paths and atomic receipts for the submission-stage experiments."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

TASK = Path(__file__).resolve().parents[1]
PROJECT = TASK.parent
PILOT = PROJECT / "1130-idea-pilot"


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(*fields):
    return sha256(json.dumps(fields,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def save(path, data, *, immutable=False):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if immutable and path.exists():
        if load(path)!=data:
            raise ValueError(f"Attempted to replace frozen receipt {path}")
        return
    with NamedTemporaryFile(dir=path.parent,prefix="."+path.name+"-",mode="w",encoding="utf-8",delete=False) as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":"))
        f.write("\n")
        temp=Path(f.name)
    if immutable:
        try:
            os.link(temp,path)
        except FileExistsError:
            if load(path)!=data:
                raise ValueError(f"Conflicting concurrent binding at {path}")
        finally:
            temp.unlink()
    else:
        temp.replace(path)


def arrays(path, **data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,prefix="."+path.name+"-",delete=False) as f:
        np.savez_compressed(f,**data)
        temp=Path(f.name)
    temp.replace(path)
