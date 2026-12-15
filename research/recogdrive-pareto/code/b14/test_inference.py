from core import *
from concurrent.futures import ThreadPoolExecutor
import gzip, hashlib

TEST = Path(os.environ.get("TEST_FEATURES", "/data/navtest"))


def load_features(r):
    folder = TEST / r["log"] / r["token"]
    data = retry((folder / "internvl_feature.gz").read_bytes)
    assert hashlib.sha256(data).hexdigest() == r["feature_id"]
    f = pickle.loads(gzip.decompress(data))
    h = f["last_hidden_state"]
    assert h.ndim == 2 and h.shape[-1] == 1536 and h.dtype == torch.float32
    return h, f["history_trajectory"], f["status_feature"]
