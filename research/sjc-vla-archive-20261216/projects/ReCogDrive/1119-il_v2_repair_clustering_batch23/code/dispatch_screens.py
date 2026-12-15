"""Progress frozen tree cuts and mixed banks through the shared batch-23 DAG."""
import argparse
from pathlib import Path

from dispatch_workflows_v2 import CODE, ROOT, submit, dispatch, read, save, ref, stamp

PROFILE = ROOT / "engineering/feedback_concurrency_real16_v2/COMPLETE.json"
OPS = ROOT / "screening/operators_v1"
PANEL = CODE/"operator_panel.py"
BANKS = CODE/"build_banks.py"
OP_SOURCES = [PANEL, BANKS, CODE/"operator_screen.py", CODE/"hierarchy_panel.py", CODE/"s0_feedback_v2.py"]
SAMPLER = CODE/"common_noise.py"


def panel(group, dep):
    proof = read(PROFILE)
    assert proof["status"] == "PASS_B23_REAL16_FEEDBACK_THROUGHPUT"
    launch_name = "panel_feedback_v2.py" if proof["production"] == "exact" else "panel_feedback.py"
    processes = 3 if proof["production"] == "exact" else 2
    manifest = OPS/group/"COMPLETE.json"
    out = OPS/group/"feedback"
    code = [*OP_SOURCES,PROFILE,SAMPLER]
    task=submit(f"b23_operator_{group}_feedback_v1",
                [CODE/launch_name,"launch",manifest,out,"--processes",processes],
                after=[dep,"b23_actual16_feedback_acceptance_v3"],files=code,priority=19,cpus=160,mem=450)
    return submit(f"b23_operator_{group}_choose_v1",[PANEL,"choose",manifest,out,OPS/group/"select"],
                  after=[task],files=code,gpus=0,cpus=10,mem=40,priority=16)


def primary_panel():
    decision = panel("primary_panel","b23_operator_primary_prepare_v1")
    prep = read(OPS/"primary_panel/COMPLETE.json")
    for item in prep["fit_proofs"]:
        name = read(item["path"])["name"]
        submit(f"b23_refit_{name}_v1",
             [PANEL,"refit",ROOT/"libraries"/name/"COMPLETE.json",
              OPS/"primary_panel/select"/(name+".json"),"--workers",6],
             after=[decision], files=OP_SOURCES,gpus=0,cpus=10,mem=25,priority=16)


def feedback(name, *, merge_parent=None, ds_proof=None):
    proof = read(PROFILE)
    processes = 3 if proof["production"]=="exact" else 2
    path = ROOT/"libraries"/name/"COMPLETE.json"
    bank = read(path)
    if bank.get("equivalent_to"):
        return
    mixed = bank["status"]=="FROZEN_B23_MIXED_BANK"
    assert mixed or bank["status"]=="FROZEN_B23_TRANSLATION_BANK"
    source = CODE/("mixed_feedback_v2.py" if mixed else "s0_feedback_v3.py")
    out = ROOT/"feedback"/name
    files = [path,PROFILE,SAMPLER,ROOT/"resources/NODE_PREFLIGHT_V2.json",CODE/"mixed_runtime.py",*OP_SOURCES]
    if ds_proof:
        files.append(ds_proof)
    if mixed:
        assert ds_proof and read(ds_proof)["status"] == "PASS_B23_MIXED_S0_DSW"
    roots = list(filter(None,[merge_parent,"b23_actual16_feedback_acceptance_v3"]))
    if mixed:
        roots.append("b23_mixed_s0_real16_v1")
    tasks = []
    for shard in range(4):
        tasks.append(submit(f"b23_s0_{name}_part{shard}_fast_v1",
                      [source,"launch",path,out/"formal_v1","--processes",processes,"--shard",shard,
                       "--shards",4,"--mode","formal"],after=roots,files=files,priority=26+shard,
                      cpus=160,mem=520))
    merger = CODE/("merge_mixed_s0_v1.py" if mixed else "merge_s0.py")
    merged = submit(f"b23_merge_{name}_fast_v1",[merger,path,out/"formal_v1",out/"merged_v1"],
                    after=tasks,files=[CODE/"s0_feedback.py",path],priority=24,gpus=0,cpus=15,
                    mem=50 if mixed else 28)
    dispatch(name, merged)


def extensions():
    result = read(ROOT/"screening/hierarchy_v1/decision/COMPLETE.json")
    assert result["status"] == "FROZEN_B23_HIERARCHY_CUTS"
    fit_receipts = []
    for winner in result["winners"]:
        name = winner["bank"]
        if winner["reuses_K32"]:
            continue
        p = ROOT/"libraries"/name/"COMPLETE.json"
        h = OPS/name/"fit"
        dep = submit(f"b23_operator_fit_{name}_v1",
                     [CODE/"operator_screen.py",p,h,"--workers",6],files=OP_SOURCES+[p],
                     gpus=0,cpus=10,mem=25,priority=16)
        fit_receipts.append((name,h/"COMPLETE.json",dep))
        feedback(name)
    if fit_receipts:
        items = [r for _,r,_ in fit_receipts]
        names = [n for n,_,_ in fit_receipts]
        group = "extension_panel"
        prepare = submit("b23_operator_extension_prepare_v1",[PANEL,"prepare",OPS/group,*items],
                         after=[d for _,_,d in fit_receipts],files=OP_SOURCES,gpus=0,cpus=12,
                         mem=35,priority=17)
        choice = panel(group,prepare)
        for name in names:
            submit(f"b23_refit_{name}_v1",[PANEL,"refit",ROOT/"libraries"/name/"COMPLETE.json",
                    OPS/group/"select"/(name+".json"),"--workers",6],after=[choice],files=OP_SOURCES,
                    gpus=0,cpus=10,mem=25,priority=16)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--primary-panel",action="store_true")
    p.add_argument("--extensions",action="store_true")
    p.add_argument("--mixed")
    p.add_argument("--parent-merge")
    p.add_argument("--smoke",type=Path)
    a=p.parse_args()
    if a.primary_panel:
        primary_panel()
    if a.extensions:
        extensions()
    if a.mixed:
        feedback(a.mixed,merge_parent=a.parent_merge,ds_proof=a.smoke)
