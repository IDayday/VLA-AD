"""Summarize paired native requested movement before any simulator scoring."""
import argparse
from pathlib import Path
import numpy as np

from frontend_sensitivity import plans
import infer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inference",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows=plans(args.inference)
    x=np.array([[r[k] for k in ("il","rl")] for _,r in sorted(rows.items())],dtype=float)
    x=x[...,:2]
    path=np.concatenate((np.zeros((len(x),2,1,2)),x),axis=2)
    segments=np.linalg.norm(np.diff(path,axis=2),axis=-1)
    lengths=segments.sum(axis=2)
    result=dict(status="accepted",scenes=len(x),heads=["il","rl"],inference_protocol_sha256=infer.filehash(args.inference/"protocol.json"),
                mean_range_m=lengths.mean(axis=0).tolist(),range_diff_greater_than_5cm=int((np.abs(np.diff(lengths,axis=1))>.05).sum()),
                mean_paired_waypoint_xy_distance_m=float(np.linalg.norm(x[:,0]-x[:,1],axis=-1).mean()),
                mean_half_second_speed_m_s=(segments.mean(axis=0)*2).tolist())
    infer.write(args.output,result)


if __name__=="__main__":
    main()
