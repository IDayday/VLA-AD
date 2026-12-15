"""Use the established trajectory-only NAVTEST v1/v2 pipeline on each ready epoch."""
from pathlib import Path
import argparse
import eval_stage5

eval_stage5.STAGE = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("epoch",type=int)
    parser.add_argument("--smoke-checkpoint",type=Path)
    args = parser.parse_args()
    if args.smoke_checkpoint:
        print(eval_stage5.evaluate(args.smoke_checkpoint,args.epoch,args.run/"smoke-navtest",smoke=True),flush=True)
    else:
        eval_stage5.from_epoch(args.run,args.epoch)
