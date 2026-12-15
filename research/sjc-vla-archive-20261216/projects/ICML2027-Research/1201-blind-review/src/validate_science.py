"""Run and cross-check the delivered public numerical ZIP after clean extraction on a pool worker."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import socket
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic
from zipfile import ZipFile

R=Path(__file__).resolve().parents[1]
OLD=R.parent/"1201-submission-study"
D=R/"delivery"
load=lambda p: json.loads(p.read_bytes())
digest=lambda p: sha256(p.read_bytes()).hexdigest()


def main():
    node=socket.gethostname()
    if node.split("-")[0] not in {"dlcapsaa397jh5ti","dlcg9k5xnudm0dsu"}:
        raise RuntimeError("Formal scientific recheck must run on an authorized worker")
    base=Path(mkdtemp(prefix="rebuilt-science-",dir=R/"tmp"))
    unpack=base/"supplement"
    output=base/"computed";output.mkdir()
    manifest=load(D/"manifest.json")["artifacts"]["supplement.zip"]
    assert digest(D/"supplement.zip")==manifest["sha256"]
    with ZipFile(D/"supplement.zip") as z:
        names=z.namelist()
        assert z.testzip() is None and len(names)==len(set(names))==manifest["members"]
        for name in names:
            p=PurePosixPath(name)
            if name.startswith("/") or ".." in p.parts: raise ValueError(name)
        z.extractall(unpack)
    members=load(unpack/"ARCHIVE_SHA256.json")
    assert set(names)==set(members)|{"ARCHIVE_SHA256.json"} and all(digest(unpack/k)==v for k,v in members.items())
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             XDG_CACHE_HOME=str(base/"cache"),TMPDIR=str(base))
    env.pop("PYTHONPATH",None)
    def run(key,args,iso=True):
        log=output/(key+".log")
        start=monotonic()
        with log.open("w") as f:
            cmd=[sys.executable,"-I" if iso else "-E","-B",*map(str,args)]
            p=subprocess.run(cmd,cwd=unpack,env=env,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            raise RuntimeError(key+" failed: "+log.read_text()[-1800:])
        return {"key":key,"duration_s":round(monotonic()-start,3),"stdout_sha256":digest(log)}
    def one(k,script,*args,iso=True):return run(k,[script,*args],iso)
    def set1():
        return [one("finite","test_small.py"),one("native","fresh-native/verify_methods.py"),
                one("baseline_main","replay.py","--data","data/formal","--output",output/"baseline_main.json"),
                one("baseline_bench","benchmarks/reproduce.py","--require-all","--output",output/"baseline_bench.json"),
                one("baseline_paired","paired_decisions.py","--output",output/"baseline_paired.json"),
                one("baseline_bounds","certificate_bounds.py","--data","data/formal","--workers","3","--output",output/"baseline_bounds.json")]
    def set2():
        return [one("matched","matched-proof/matched_order.py","--bundle",".","--workers","4","--output",output/"matched.json"),
                one("witness","matched-proof/witness_display.py","--bundle",".","--audit",output/"matched.json","--output",output/"witness.json"),
                one("headroom","matched-proof/headroom.py","--bundle",".","--output",output/"headroom.json"),
                one("theorem","matched-proof/threshold_theorem.py","--output",output/"theorem.json")]
    def set3():
        return [one("gap_self","known-gap/gap_axis.py","--self-test"),
                one("gap_run","known-gap/gap_axis.py","--data","data/formal","--split","confirmation","--workers","4","--output",output/"gap"),
                one("gap_summary","known-gap/summarize.py","--input",output/"gap","--manifest","data/formal/manifest.json","--output",output/"gap-summary.json"),
                one("frame_audit","known-gap/audit_native.py","--data","data/formal","--output",output/"frames.json",iso=False)]
    def set4():
        return [one("learn","hard-learner/reproduce.py","--workers","4",iso=False)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        recs=[r for result in pool.map(lambda f:f(),[set1,set2,set3,set4]) for r in result]
    # Verify the public join independently of the author-side row ordering.
    recs.append(one("native-learner-join","menu-link/verify_links.py","--methods","fresh-native","--board","hard-learner/board.npz"))
    for now,ref in [("matched","matched_order"),("witness","witness-display"),("headroom","headroom"),("theorem","single-lead-theorem")]:
        assert load(output/f"{now}.json")==load(unpack/f"matched-proof/measured/{ref}.json"),now
    join=load(output/"native-learner-join.log")
    assert join["native_cells_verified"]==7320 and join["historical_training_cells_outside_native_package"]==2100
    native=load(output/"native.log")
    assert native==load(R/"results/fresh-menus/FORMAL_ACCEPTANCE.json")["portable_result"]
    learned=load(output/"learn.log")
    assert learned["status"]=="accepted" and learned["student_refits"]==242 and learned["confirmation_anchors"]==67
    frames=load(output/"frames.json")
    assert frames==load(unpack/"known-gap/native-frame-audit.json") and frames["native_frames"]==38080 and not frames["mismatches"]
    new=load(output/"gap-summary.json");old=load(unpack/"known-gap/confirmation-summary.json")
    for key in ["cases","recordings","targets","native_failures","coverage","all_columns_prefix_geometry","independent_sat","distinct_threshold_cases"]:
        assert new["all"][key]==old["all"][key],key
    for profile in ["nominal","millimetre_guard"]:
        x,y=new["all"][profile],old["all"][profile]
        for name in x["methods"]:assert x["methods"][name]["calls"]==y["methods"][name]["calls"]
        for k in ["minimum_full_joint","minimum_full_local","minimum_winner_joint","minimum_winner_local","comparisons"]:
            assert x[k]==y[k],(profile,k)
    prev=OLD/load(OLD/"results/submission-acceptance.json")["isolation_output"]
    for newfile,original in [("baseline_main","main"),("baseline_bench","benchmarks"),("baseline_paired","paired")]:
        assert load(output/(newfile+".json"))==load(prev/(original+".json")),newfile
    def minima(path):
        return {row["case"]:{mode:{target:skill["count"] for target,skill in values.items()} for mode,values in row["proofs"].items()}
                for row in load(path)["cases"]}
    assert minima(output/"baseline_bounds.json")==minima(prev/"bounds.json")
    receipt={"status":"accepted","archive_sha256":manifest["sha256"],"members":len(names),"host":node,"workdir":str(base.relative_to(R)),
             "commands":recs,"matches":["SHA-256 of all extracted members","57 original native tables","full and winner exact minima",
             "7 original cross-engine panels","28 linked reactive recordings","all four proof/order comparisons","case 041 geometry",
             "all headroom strata","1531-table threshold assertion","57 known-gap panels, query costs and certificates",
             "38080 observed lead-contact flags","7320 new native outcomes and their learner rows","242 hard-label refits and all endpoints"]}
    (R/"results/archive-science.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":main()
