"""Replace unclaimed v1 multi-checkpoint evaluation paths after a monitor-phase fix."""
import json
from pathlib import Path

from dispatch_workflows import POOL, ROOT, read, save, stamp
from dispatch_workflows_v2 import dispatch

P = POOL/"pools/main"
BANKS=("average_k32","ward_k32","gmm_k32","dbscan_k11","dbscan_match_all_k11","dbscan_match_retained_k11")


def mapping(bank):
    root = f"b23_workflow_{bank}_"
    old = {}
    for p in (P/"tasks").glob(root+"*v1.json"):
        n = p.stem
        if any(n.endswith(end + "_v1") for end in
             ("eval_tune","freeze","preview_test","choices_train","choices_test","selected_train",
              "selected_test","eval_train","eval_test")):
            old[n]=n.removesuffix("_v1")+"_v2"
    assert len(old)==23,(bank,len(old))
    for n in old:
        assert not (P/"claims"/n).exists() and not (P/"results"/(n+".json")).exists(), n
    return old


def main():
    planned = {b:mapping(b) for b in BANKS}
    # None of the replaced leaves is eligible until the new S0 labels and the
    # same A/F checkpoints complete; the original upstream jobs stay intact.
    for bank, old in planned.items():
        assert all(not (P/"claims"/n).exists() for n in old)
        dispatch(bank,f"b23_merge_{bank}_s0_v2")
        for n,m in old.items():
            assert (P/"tasks"/(m+".json")).is_file(),m
        folder=P/"archive/b23_eval_v1_progress_names"
        folder.mkdir(exist_ok=True)
        for n in old:
            assert not (P/"claims"/n).exists()
            source=P/"tasks"/(n+".json")
            target=folder/source.name
            assert not target.exists()
            source.rename(target)
    save(ROOT/"resources/EVAL_DAG_REVISION_V2.json",dict(status="ACTIVE_B23_V2_EVALUATION_PROGRESS",
          time=stamp(),scientific_payload_paths_unchanged=True,
          v1_replaced_before_any_claim=True,upstream_graph_preserved=True,mapping=planned))


if __name__=="__main__":
    main()
