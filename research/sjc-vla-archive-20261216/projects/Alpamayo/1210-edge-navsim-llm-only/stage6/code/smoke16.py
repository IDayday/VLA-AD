"""Complete one 16-card epoch, reload its full checkpoint, then complete the second."""
import argparse
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory

from node_entry import ipv4_interface, transport_settings
from source_data import ROOT, read, write, digest
from stage5_state import checkpoint_receipt, checkpoint_files


def main(run):
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    assert len(devices)==len(set(devices))==16
    meta=read(run/"roster-accepted.json")
    assert digest(run/"roster.json")==meta["roster_sha256"]
    assert (meta["global_batch"],meta["optimizer_steps_per_epoch"])==(192,3)
    assert read(ROOT/"records/dsw-objectives.json")["status"]=="PASS"
    iface,address=ipv4_interface()
    with TemporaryDirectory(prefix="edge-stage6-smoke16-",dir="/dev/shm") as local:
        env=dict(os.environ,STAGE6_NNODES="1",STAGE5_NODE_TMPDIR=local,
                 STAGE5_STAGED_ALLREDUCE="1",PCCL_ALGO="Ring",PCCL_PROTO="Simple",
                 STAGE5_PROFILE_DIR=str(run/"timing"))
        env.update(transport_settings("rdma-host",iface))
        for phase in ("first-epoch","resume"):
            command=["/bin/bash",str(ROOT/"code/train.sh"),"multicard-smoke",str(run/"config")]
            if phase=="first-epoch":
                command.append("callbacks.audit.stop_after_epoch=1")
            else:
                checkpoint=Path(read(run/"train/epoch-01.json")["checkpoint"])
                command.append(f"trainer.resume_from_checkpoint={checkpoint}")
            with (run/f"{phase}.log").open("ab") as stream:
                subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
            epoch=1 if phase=="first-epoch" else 2
            receipt=read(run/"train"/f"epoch-{epoch:02}.json")
            assert (receipt["status"],receipt["world_size"],receipt["step"],receipt["max_steps"])==(
                    "PASS",16,epoch*3,6)
            assert receipt["files"]==checkpoint_receipt(Path(receipt["checkpoint"]),16)
            assert set(receipt["files"])==set(checkpoint_files(16))
            assert read(run/"train"/f"training-audit-{epoch:02}.json")["status"]=="PASS"
            write(run/f"{phase}-accepted.json",dict(status="PASS",epoch=epoch,step=receipt["step"],
                  checkpoint=receipt["checkpoint"],world_size=16,interface=iface,address=address))
            print(phase,"PASS",receipt["checkpoint"],flush=True)
    before=read(run/"train/checkpoint-3/trainer_state.json")
    after=read(run/"train/checkpoint-6/trainer_state.json")
    assert before["global_step"]==3 and after["global_step"]==6
    for step in (1,3,6):
        w=read(run/"train"/f"weights-step-{step:05}.json")
        assert w["status"]=="PASS" and abs(w["normalized_weight_sum"]-192)<.001
    from verify_frozen import verify
    frozen=verify(ROOT.parent.parent/"public/models/Alpamayo2-Edge",run/"train/checkpoint-6")
    accepted=dict(status="PASS",world_size=16,node=os.uname().nodename,global_batch=192,
                  micro_batch=1,accumulation=12,epochs=2,steps=6,valid_samples_per_epoch=480,padded_per_epoch=96,
                  resumed=True,frozen=frozen,roster_sha256=meta["roster_sha256"],
                  checkpoints=[read(run/"train"/f"epoch-{i:02}.json") for i in (1,2)])
    write(run/"accepted.json",accepted)
    write(ROOT/"records/smoke16-accepted.json",dict(status="PASS",run=str(run),world_size=16,
          resumed=True,global_batch=192,receipt_sha256=digest(run/"accepted.json")))
    print("PASS",accepted["node"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    main(p.parse_args().run)
