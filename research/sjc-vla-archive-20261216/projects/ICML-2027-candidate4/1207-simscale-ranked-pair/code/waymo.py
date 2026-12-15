"""Evaluate the fixed expanded actors on the identical original 479 Waymo frames."""
from pathlib import Path
import sys

from source import HOME, ORIGINAL, read, write
from capture import digest

prior=ORIGINAL/"src/edge_waymo"
sys.path.insert(0,str(prior))
import extension_heads as official

official.TASK=HOME
actual_features=official.ROOT/"dlc/features-complete.json"
official.ROOT=HOME/"results/waymo/synthetic"


def main():
    phase, role = sys.argv[1:]
    arm=f"c4-scale-synthetic-{role}-p6-r3"
    policy=HOME/"inputs/policies"/(arm+".json")
    summary=official.ROOT/"heads"/arm/"dlc/accepted.json"
    if phase=="infer":
        if not actual_features.is_file():
            raise ValueError("Missing audited original Waymo features")
        link=official.ROOT/"dlc/features-complete.json"
        link.parent.mkdir(exist_ok=True,parents=True)
        try:
            link.symlink_to(actual_features)
        except FileExistsError:
            if link.resolve() != actual_features.resolve():
                raise ValueError("The paired Waymo roles must use the same audited feature manifest")
        checkpoint=digest(policy)
        proof=official.ROOT/"heads"/arm/"source-proof.json"
        write(proof,{"policy":checkpoint,"expanded_training":digest(HOME/"records/synthetic-weight-scope.json")})
        official.freeze(arm,policy,HOME/"code/action.py",proof,checkpoint)
        official.infer(arm,"dlc")
    elif phase=="score":
        official.score(arm,"dlc")
        if read(summary)["results"]["paired"]["count"]!=479:
            raise ValueError("Expected all 479 official rated frames")
    else:
        raise ValueError("Use infer or score")


if __name__=="__main__":
    main()
