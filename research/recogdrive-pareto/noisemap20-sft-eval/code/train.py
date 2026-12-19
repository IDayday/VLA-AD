"""Explicit Stage 2 mode for the official run_training_recogdrive entrypoint."""
import json, os, time, argparse, hashlib, sys
from pathlib import Path
import numpy as np
import torch, torch.distributed as dist
import pytorch_lightning as pl
from torch.utils.data import DataLoader, DistributedSampler
from intent_model import create, IntentModule, collate
from navsim.planning.script.run_training_recogdrive import (
    StepCheckpointCallback,
    KEY_CHECKPOINT_STEPS,
)

P1 = Path(os.environ["P1"])
DES = P1 / "design"
NAV = Path(os.environ["NAV8"])
LOC = Path(os.environ["FEATURE_LOCAL"])
from cadence import epochs

EPOCHS = epochs(200)


def read(k, path=DES):
    return np.load(path / (k + ".npy"), mmap_mode="r")


class Sampler(DistributedSampler):
    def __iter__(self):
        return ((self.epoch, i) for i in super().__iter__())


class Data:
    def __init__(self, train, arm, seed, probe=False):
        self.arm = arm
        self.train = train
        self.token = read("tokens", NAV)
        self.rows = np.flatnonzero(read("split") == (0 if train else 1))
        self.gt = read("gt")
        self.gty = read("gt_label")
        self.plan = read("plan", NAV)
        self.labels = read("label")
        self.support = read("support")
        self.sel = read("select" + str(seed))
        self.drop = read("drop" + str(seed))
        self.neg = read("negative" + str(seed))
        n = len(self.token)
        self.raw = np.memmap(
            LOC / "vision.dat", mode="c", dtype=np.uint16, shape=(n, 2800, 1536)
        )
        self.state = np.memmap(
            LOC / "small.dat", mode="c", dtype="float32", shape=(n, 24)
        )
        self.indices = np.arange(len(self.rows))
        if probe:
            done = np.memmap(LOC / "done.dat", mode="r", dtype="uint8", shape=n)
            if os.environ.get("QUICK_IL"):
                self.indices = np.load(
                    P1 / ("mini-train.npy" if train else "mini-val.npy")
                )
                assert done[self.rows[self.indices]].all()
            else:
                self.indices = np.flatnonzero(done[self.rows])[: 1024 if train else 256]
        else:
            assert (LOC / "complete").read_text() == hashlib.sha256(
                self.token.tobytes()
            ).hexdigest()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        e, j = item
        col = self.indices[j]
        i = self.rows[col]
        st = torch.from_numpy(self.state[i])
        x = dict(
            last_hidden_state=torch.from_numpy(self.raw[i]).view(torch.bfloat16),
            history_trajectory=st[:12].view(4, 3),
            high_command_one_hot=st[12:16],
            status_feature=st[16:],
        )
        q = np.zeros(8, "f")
        z = 8
        if self.train and self.arm not in ("A", "C"):
            k = self.sel[e, col]
            target = self.plan[k]
            if self.arm != "B":
                z = int(self.labels[k])
                assert self.support[i, z]
                q = self.support[i].astype("f")
                q /= q.sum()
                if self.arm == "D10" and self.drop[e, col]:
                    z = 8
                if self.arm == "neg":
                    z = int(self.neg[e, col])
        else:
            target = self.gt[i]
            if self.train and self.arm == "C":
                z = int(self.gty[i])
                q[z] = 1.0
        y = dict(
            trajectory=torch.tensor(target),
            row=torch.tensor(i),
            q=torch.from_numpy(q),
            z=torch.tensor(z),
        )
        return x, y, str(self.token[i])


class Progress(pl.Callback):
    def __init__(self, path):
        self.path = path
        self.start = time.monotonic()
        self.t = self.start
        self.prev = 0

    def put(self, tr, **d):
        if not tr.is_global_zero:
            return
        row = dict(
            epoch=tr.current_epoch + 1,
            step=tr.global_step,
            elapsed=round(time.monotonic() - self.start, 2),
            **d,
        )
        print("RUN", json.dumps(row, allow_nan=False), flush=True)
        with (self.path / "progress.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)

    def on_fit_start(self, tr, m):
        assert tr.world_size == 8
        opt = tr.optimizers[0]
        assert isinstance(opt, torch.optim.AdamW)
        assert {id(p) for g in opt.param_groups for p in g["params"]} == {
            id(p) for p in m.parameters() if p.requires_grad
        }
        assert all(
            g["betas"] == (0.9, 0.95) and g["weight_decay"] == 1e-4
            for g in opt.param_groups
        )
        self.put(
            tr,
            phase="ready",
            trainable=sum(v.numel() for v in m.parameters() if v.requires_grad),
            world=tr.world_size,
            lr=opt.param_groups[0]["lr"],
        )

    def on_before_optimizer_step(self, tr, m, opt):
        if tr.global_step not in (0, 1, 4):
            return
        h = m.agent.action_head
        names = ["embedding", "route"] if hasattr(h, "route") else []
        values = (
            [h.model.timestep_encoder.intent.weight, h.route[-1].weight]
            if names
            else []
        )
        names += ["output"]
        values += [h.model.final_layer.modulation_proj[-1].weight]
        grad = torch.stack([v.grad.float().norm() for v in values])
        all_g = [torch.zeros_like(grad) for _ in range(8)]
        dist.all_gather(all_g, grad)
        assert all(torch.allclose(grad, k, equal_nan=True) for k in all_g)
        if torch.isfinite(grad).all():
            self.put(tr, phase="gradient", norms=dict(zip(names, grad.tolist())))

    def on_train_batch_end(self, tr, m, outputs, batch, batch_idx):
        if tr.global_step in (1, 2, 5, 10, 20, 50) or tr.global_step % 100 == 0:
            torch.cuda.synchronize()
            now = time.monotonic()
            self.put(
                tr,
                phase="train",
                loss=float(outputs["loss"]),
                lr=tr.optimizers[0].param_groups[0]["lr"],
                interval=round(now - self.t, 3),
                updates=tr.global_step - self.prev,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
            self.t = now
            self.prev = tr.global_step

    def on_validation_epoch_end(self, tr, m):
        if tr.current_epoch + 1 in EPOCHS:
            tr.save_checkpoint(
                str(self.path / f"epoch{tr.current_epoch+1}.ckpt"), weights_only=True
            )

    def on_train_epoch_end(self, tr, m):
        self.put(
            tr,
            phase="epoch",
            metrics={
                k: float(v)
                for k, v in tr.callback_metrics.items()
                if k
                in (
                    "train/loss_epoch",
                    "val/loss_epoch",
                    "route_ce",
                    "train/diffusion_loss_epoch",
                )
            },
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["A", "B", "C", "D0", "D10", "neg"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, choices=[19, 37, 71], default=19)
    ap.add_argument("--init", choices=["stage2", "il"], default="stage2")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--scale", type=float, default=0.2)
    args = ap.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("nccl")
    assert torch.cuda.device_count() == 8 and dist.get_world_size() == 8
    pl.seed_everything(args.seed, workers=True)
    args.out.mkdir(parents=True, exist_ok=True)
    trn = Data(True, args.arm, args.seed, args.probe)
    val = Data(False, args.arm, args.seed, args.probe)
    loaders = []
    for d in (trn, val):
        sampler = Sampler(d, shuffle=d.train, seed=args.seed, drop_last=False)
        loaders.append(
            DataLoader(
                d,
                batch_size=16,
                collate_fn=collate,
                sampler=sampler,
                pin_memory=True,
                num_workers=2,
                persistent_workers=True,
                prefetch_factor=2,
            )
        )
    a = create(args.arm, args.init)
    if hasattr(a.action_head, "route"):
        with torch.no_grad():
            a.action_head.model.timestep_encoder.intent.weight.mul_(args.scale / 0.04)
    m = IntentModule(a)
    if rank == 0:
        state = a.action_head.state_dict()
        h = hashlib.sha256()
        for k, v in state.items():
            if ".intent." not in k and not k.startswith("route."):
                h.update(v.detach().cpu().numpy().tobytes())
        doc = dict(
            arm=args.arm,
            seed=args.seed,
            initialization=args.init,
            scale=args.scale,
            probe=args.probe,
            epochs=200,
            train=len(trn),
            val=len(val),
            steps=len(loaders[0]),
            precision="16-mixed",
            trunk=h.hexdigest(),
            torch=str(torch.__version__),
            lightning=pl.__version__,
            indices=json.loads((DES / "exposure.json").read_text())["seeds"][
                str(args.seed)
            ]["indices"],
        )
        spec = args.out / "config.json"
        if args.resume:
            assert json.loads(spec.read_text()) == doc
        else:
            with spec.open("x") as f:
                json.dump(doc, f, indent=2)
        print(doc, flush=True)
    callbacks = [
        Progress(args.out),
        pl.callbacks.ModelCheckpoint(
            dirpath=args.out / "checkpoints",
            monitor="val/loss_epoch",
            mode="min",
            save_top_k=5,
            save_last=True,
            filename="best-{epoch}-{step}",
        ),
        StepCheckpointCallback(args.out, list(KEY_CHECKPOINT_STEPS)),
    ]
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=8,
        strategy="ddp",
        precision="16-mixed",
        num_nodes=1,
        accumulate_grad_batches=1,
        max_epochs=200,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        default_root_dir=str(args.out),
        callbacks=callbacks,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        use_distributed_sampler=False,
        **(
            dict(
                max_steps=(
                    128 if os.environ.get("QUICK_IL") else 16 if args.resume else 8
                ),
                limit_val_batches=(8 if os.environ.get("QUICK_IL") else 2),
            )
            if args.probe
            else {}
        ),
    )
    trainer.fit(
        m,
        train_dataloaders=loaders[0],
        val_dataloaders=loaders[1],
        ckpt_path=str(args.resume) if args.resume else None,
    )
    if rank == 0:
        (args.out / "complete").write_text(str(trainer.global_step))


if __name__ == "__main__":
    main()
