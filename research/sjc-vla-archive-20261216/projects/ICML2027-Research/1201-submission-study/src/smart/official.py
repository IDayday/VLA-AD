"""Load the official SMART weights and only the Bosch modules needed by traffic inference."""

import hashlib
from importlib.abc import MetaPathFinder
from importlib.machinery import SourceFileLoader
from importlib.util import find_spec, spec_from_file_location
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
BOSCH = ROOT / "env/upstream/interactive-closed-loop"
SMART = ROOT / "env/upstream/SMART"
WEIGHTS = ROOT / "env/smart-inputs/nuplan-smart.ckpt"
CONFIG = BOSCH / "script/config/common/model/smart_model_simulation.yaml"
OVERLAY = (
    "simulation.observation.abstract_ml_agents", "simulation.observation.smart_agents",
    "script.smart_wrapper", "script.nuplan2argo",
    "training.preprocessing.feature_builders.smart_feature_builder",
    "training.preprocessing.feature_builders.preprocess_waymo",
    "training.preprocessing.feature_builders.utils",
    "training.preprocessing.features.smart_input",
    "training.preprocessing.features.smart_target_feature",
    "training.preprocessing.target_builders.smart_waymo_target_builder",
)


class BoschModules(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        prefix = "nuplan.planning."
        if not fullname.startswith(prefix):
            return None
        short = fullname.removeprefix(prefix)
        if short not in OVERLAY:
            return None
        source = BOSCH.joinpath(*short.split("."))
        if source.is_dir():
            return spec_from_file_location(fullname, source / "__init__.py", submodule_search_locations=[str(source)])
        source = source.with_suffix(".py")
        loader = ExplicitNumericImport(fullname, str(source)) if short == "script.nuplan2argo" else None
        return spec_from_file_location(fullname, source, loader=loader)


class ExplicitNumericImport(SourceFileLoader):
    """Use NumPy directly in the optional training converter's module imports."""

    def get_data(self, path):
        contents = super().get_data(path)
        if path == self.path:
            wildcard = b"from tutorials.utils.tutorial_utils import *"
            if contents.count(wildcard) != 1:
                raise RuntimeError("Unexpected Bosch training converter imports")
            contents = contents.replace(wildcard, b"import numpy as np")
        return contents


def install_overlay():
    if any(isinstance(f, BoschModules) for f in sys.meta_path):
        return
    if set(sys.modules) & {f"nuplan.planning.{name}" for name in OVERLAY}:
        raise RuntimeError("Install the audited Bosch overlay before importing affected nuPlan modules")
    sys.meta_path.insert(0, BoschModules())


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_model(traffic_wrapper=False):
    import numpy as np
    import torch
    from omegaconf import OmegaConf

    # The Bosch feature builder and AV2 0.3.5 still use these NumPy 1.23 aliases.
    np.__dict__.setdefault("bool", np.bool_)
    np.__dict__.setdefault("str", str)

    def infer_only_spec(name, *args, **kwargs):
        # TorchMetrics eagerly probes optional BERT scoring. The base image's
        # text stack has a cyclic import, and traffic inference uses no text metrics.
        return None if name == "transformers" else find_spec(name, *args, **kwargs)

    with patch("importlib.util.find_spec", infer_only_spec):
        from smart.model.smart import SMART as Network

    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    loaded = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    cfg = OmegaConf.load(CONFIG)
    state = loaded["state_dict"]
    if traffic_wrapper:
        from hydra.utils import instantiate
        model = instantiate(cfg)
        network = model.smart
    else:
        model = network = Network(cfg.model_config)
    network.load_state_dict(state, strict=True)
    return model.eval(), {
        "weights_sha256": sha256(WEIGHTS), "config_sha256": sha256(CONFIG),
        "checkpoint_epoch": loaded.get("epoch"), "checkpoint_global_step": loaded.get("global_step"),
        "checkpoint_lightning": loaded.get("pytorch-lightning_version"), "torch": torch.__version__,
        "state_dict_tensors": len(state), "parameters": sum(p.numel() for p in network.parameters()),
        "raw_tokens_sha256": {name: sha256(SMART / "smart/tokens" / name)
                              for name in ("map_traj_token5.pkl", "cluster_frame_5_2048.pkl")},
        "device": str(next(model.parameters()).device), "strict_state_match": True,
        "optional_torchmetrics_bert_import_skipped": True,
        "load_seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrapper", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    install_overlay()
    _, result = load_model(args.wrapper)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
