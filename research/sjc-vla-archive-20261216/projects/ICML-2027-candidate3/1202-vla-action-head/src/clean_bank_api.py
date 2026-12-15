"""Policy-side clean action lookup and mmap supervision access."""

from pathlib import Path

import numpy as np

import clean_bank as bank


AUX_CAUSAL_COLUMNS = (16, 18, 12, 13, 14, 15)


class CleanActionBank:
    """1024 physical commands and an observed-state-only candidate gate."""

    def __init__(self, path=None):
        path = bank.ROOT / "BANK.npz" if path is None else Path(path)
        with np.load(path, allow_pickle=False) as source:
            self.poses = source["poses"]
            self.observed_state = source["observed_state"]
        if self.poses.shape != (bank.CLUSTERS, 8, 3) or self.observed_state.shape != (bank.CLUSTERS, 6):
            raise ValueError("Unexpected clean action bank dimensions")
        self.interval = bank.INTERVAL

    def candidate_ids(self, aux, tokens=None):
        """Select previous offline IDs with tokens, or derive exploration solely from aux."""
        aux = np.asarray(aux)
        standalone = aux.ndim == 1
        if standalone:
            aux = aux[None]
        if aux.ndim != 2 or aux.shape[1] != 24 or aux.shape[0] == 0:
            raise ValueError("Expected [24] or [B,24] observed aux")
        state = np.ascontiguousarray(aux[:, AUX_CAUSAL_COLUMNS], dtype="<f4")
        if not np.isfinite(state).all():
            raise ValueError("Observed motion or route command contains NaN or Inf")
        if tokens is None:
            tokens = [bank.score.sha256(row.tobytes()).hexdigest() for row in state]
        elif isinstance(tokens, str):
            tokens = [tokens]
        ids = np.stack([bank.select_candidates(t, observed, self.observed_state)
                        for t, observed in zip(tokens, state, strict=True)])
        return ids[0] if standalone else ids

    def deploy_ids(self, aux):
        """Only the 40 nearest observed-state actions, with no scene identifier."""
        return self.candidate_ids(aux)[..., :40]


class CleanLabels:
    """Read one native version and frozen panel by token or row index."""

    def __init__(self, root, verify_hashes=False):
        self.root = Path(root)
        self.proof = bank.score.read(self.root / "complete.json")
        self.seal = bank.score.read(self.root / "seal.json")
        fields = ("token", "candidate_ids", "metrics")
        self.tokens, self.candidate_ids, self.metrics = [self._open(key, verify_hashes) for key in fields]
        self.metric_names = tuple(self.proof["metrics"])
        self.by_token = {token: i for i, token in enumerate(self.tokens.tolist())}
        if len(self.by_token) != self.proof["coverage"] or len(self.metric_names) != self.metrics.shape[-1]:
            raise ValueError("Clean label index disagrees with the completion receipt")

    def _open(self, key, verify_hashes):
        descriptor = self.proof["files"][key]
        path = self.root / descriptor["path"]
        if verify_hashes and bank.score.digest(path) != descriptor["sha256"]:
            raise ValueError(f"Clean label file changed at {path}")
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if data.shape != tuple(descriptor["shape"]):
            raise ValueError(f"Clean label shape changed at {path}")
        return data

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, key):
        idx = self.by_token[key] if isinstance(key, str) else key
        return self.candidate_ids[idx], self.metrics[idx]
