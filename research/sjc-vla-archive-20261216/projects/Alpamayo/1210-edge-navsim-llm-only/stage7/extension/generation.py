"""Use the accepted NAVTEST predictor and collect paired SFT losses in the same pass."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from campaign_stage7_v2 import RUN, SEED, STAGE, TASK
from measure import evaluate as joint_loss
from poollib.common import atomic, read, sha
import visuals


BATCH4 = Path(os.environ["BATCH4"])
original_identity = visuals.identity()
visuals.directory = lambda log: TASK / "work/evaluation/frames" / log
visuals.VIEWS = tuple((camera, wide) for camera, wide in visuals.VIEWS if not wide)
cache_identity = hashlib.sha256(original_identity.encode() + (TASK/"code/generation.py").read_bytes()).hexdigest()
visuals.identity = lambda: cache_identity
spec = importlib.util.spec_from_file_location("batch4_predictor", BATCH4/"selection/code/generation.py")
predictor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(predictor)


class JointAgent(predictor.Agent):
    def __init__(self, checkpoint):
        super().__init__(checkpoint, wide=False)
        self.model.requires_grad_(False)
        config = OmegaConf.load(RUN/"config.yaml").data
        folder = STAGE/"loss/data"
        assert sha(folder/"TEST.json") == read(STAGE/"loss/data.json")["manifests"]["TEST.json"]
        make_dataset = instantiate(config.train_dataset, _partial_=True, _convert_="partial")
        self.test = make_dataset(model_config=self.model.config, index_dir=str(folder), split="TEST")
        self.scene_index = {token: i for i, (token, _, _) in enumerate(self.test.rows)}

    def predict_and_loss(self, case, check=False):
        token = case[0]
        if token not in self.scene_index:
            return self.predict(case, seed=SEED, check=check), None
        model = self.model.vlm.model
        vision = model.get_image_features
        features = []

        def capture(*args, **kwargs):
            output = vision(*args, **kwargs)
            features.append(output)
            return output

        with patch.object(model, "get_image_features", capture):
            plan = self.predict(case, seed=SEED, check=check)
        assert len(features) == 1
        sample = self.test[self.scene_index[token]]
        assert sample["clip_id"] == token
        batch = self.collator([sample])
        inputs = {key: {k: v.cuda() for k,v in batch[key].items()}
                  for key in ("tokenized_data", "traj_data")}
        inputs["labels_mask"] = batch["labels_mask"].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            loss = joint_loss(self.model, token, inputs, vision=features[0])
            if check:
                direct = joint_loss(self.model, token, inputs)
                torch.testing.assert_close(loss, direct, rtol=0, atol=0)
                np.testing.assert_array_equal(plan, self.predict(case, seed=SEED, check=True))
        assert torch.isfinite(loss).all() and loss[3].item() == 0
        return plan, loss[:2].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("split", choices=["TEST"])
    parser.add_argument("group")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = read(predictor.SEL/"index/TEST.json")
    if args.smoke:
        rows = rows[:3]
    model = JointAgent(args.checkpoint)
    pred = args.output/"pred"
    pred.mkdir(parents=True, exist_ok=True)
    for block, cases in enumerate(predictor.blocks(rows)):
        if block % args.world != args.rank:
            continue
        out = pred/f"{block:05}.npz"
        lossfile = args.output/"loss"/f"{block:05}.json"
        if out.exists():
            assert lossfile.exists()
            continue
        for log in {row[1] for row in cases}:
            predictor.generate_log(log)
        results = [model.predict_and_loss(row, check=args.smoke) for row in cases]
        atomic(lossfile, {row[0]: los for row, (_, los) in zip(cases, results, strict=True) if los is not None})
        tmp = out.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez(stream, token=[row[0] for row in cases], plan=[plan for plan, _ in results], seed=args.seed)
        tmp.replace(out)


if __name__ == "__main__":
    main()
