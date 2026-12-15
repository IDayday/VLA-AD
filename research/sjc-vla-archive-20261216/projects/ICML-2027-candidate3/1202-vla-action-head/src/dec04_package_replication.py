"""Build and independently execute the compact numerical reproduction bundle for frozen F."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from navhard_recording_clusters import parents
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha

sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as native


OUT = ROOT/"delivery/submission-f"
RESUME = ROOT/"evidence/resume-1204"
REFS = ["base","reconstructed-common","exact-base","actual-recurrent","reconstructed-all"]
PUBLIC = ["base","window-1","window-2","window-3","online"]


def collect():
    arrays, source = {}, {}
    def frame(spec, tokens, cases, version, hard):
        source[str(Path(spec["path"]).relative_to(ROOT))] = spec["sha256"]
        fields = native.score.V1_FIELDS if version=="v1.1" else native.score.V2_FIELDS
        return native.load_scores(spec,tokens,cases,fields,hard).loc[tokens]
    for key,scope,cohort in (("confirmation","TUNE-confirmation","tune-confirmation"),("navtest","TEST","navtest"),
                            ("navhard","NAVHARD","navhard")):
        ver = "v2.2"
        split,tokens,cases,groups,sessions,_ = native.cohort(cohort,ver)
        exp = ROOT/"evidence/native"
        directory = exp/"three-references-v1"/scope/ver
        specs = native.native_rows(directory,REFS,split,ver,tokens)
        if key!="confirmation":
            specs += native.native_rows(exp/"stream-api-dec04"/scope/ver,["streaming"],split,ver,tokens)
        if key=="navhard":
            specs += native.native_rows(exp/"augmented-api-dec04"/scope/ver,["augmented-api"],split,ver,tokens)
        frames = [frame(spec,tokens,cases,ver,groups is not None) for spec in specs]
        arrays[key+"_rows"] = np.stack([f["score"].to_numpy() for f in frames],axis=1)
        if groups is None:
            labels = [sessions[t] for t in tokens]
        else:
            pos = {t:i for i,t in enumerate(tokens)}
            arrays["navhard_weights"] = np.stack([f["weight"].to_numpy() for f in frames],axis=1)
            roots,children,offset = [],[],[0]
            for a,b in groups:
                roots.append([pos[a],pos[b]])
                children.extend([[pos[c],pos[d]] for c,d in groups[(a,b)]])
                offset.append(len(children))
            arrays.update(navhard_root_rows=np.asarray(roots,np.int32),navhard_child_rows=np.asarray(children,np.int32),
                          navhard_child_offsets=np.asarray(offset,np.int32))
            labels = [r["session"] for r in parents()[4]]
        arrays[key+"_recording"] = np.unique(labels,return_inverse=True)[1].astype(np.int16)
        if key=="navtest":
            spec = native.native_rows(exp/"stream-api-dec04"/scope/"v1.1",["streaming"],split,"v1.1",tokens)[0]
            arrays["navtest_v1_stream"] = frame(spec,tokens,cases,"v1.1",False)["score"].to_numpy()
    store = ROOT/"cache/world4scorer-public/full"
    path = store/"predictions/routing.npz"
    mechanism = read(RESUME/"native-audit/world4scorer-mechanism-verified.json")
    for name in ("predictions/routing.npz","mechanism/audited-chains.npz"):
        rel = str((store/name).relative_to(ROOT))
        if sha(store/name)!=mechanism["mechanism_sources"][rel]:
            raise ValueError("World4Scorer transition evidence changed")
        source[rel] = mechanism["mechanism_sources"][rel]
    with np.load(path) as r, np.load(store/"mechanism/audited-chains.npz") as m:
        tokens = r["token"].tolist()
        pos = {t:i for i,t in enumerate(tokens)}
        order = [r["names"].tolist().index(p) for p in PUBLIC]
        rows = [pos[t] for t in m["token"]]
        arrays["world4_window_slots"] = r["action_id"][rows][:,order].astype(np.uint8)
        arrays["world4_unequal_comparisons"] = m["ec_mismatch"].astype(np.uint16)
        arrays["world4_local_maps"] = m["local_F"].astype(np.uint8)
    for key,version in (("v1","v1.1"),("v2","v2.2")):
        records = read(RESUME/"native-audit/world4scorer-opened"/("opened-"+version+".json"))["sources"]
        specs = {s["name"]:s for s in records}
        arrays["world4_"+key] = np.stack([frame(specs[n],tokens,tokens,version,False)["score"].to_numpy() for n in PUBLIC],axis=1)
    return arrays,source


def verify_output(data):
    def check(left,right):
        np.testing.assert_allclose(left,right,rtol=0,atol=5e-10)
    for k,s in (("confirmation","TUNE-confirmation"),("navtest","TEST"),("navhard","NAVHARD")):
        summary = read(ROOT/"results/three-references-v1"/s/"summary.json")["results"]["v2.2"]["individual_scores"]
        check(data[k]["mean_points"][:5],[100*summary[n] for n in REFS])
        if k=="navhard":
            val = read(RESUME/"navhard-common-starts.json")["recording_fraction"]
            check(data[k]["common_start_recovery_percent"],100*val["fraction"])
            check(data[k]["recovery_ci95_percent"],100*np.array(val["interval"]))
        else:
            effects = read(ROOT/"results/three-references-v1"/s/"paired-two-increments.json")
            val = effects["matched_recovery_fraction"]
            check(data[k]["common_start_recovery_percent"],100*val["point"])
            check(data[k]["recovery_ci95_percent"],100*np.array(val["recording_ci95"]))
            check(data[k]["increments"]["second_minus_first"]["ci95_points"],100*np.array(effects["second_minus_first"]["recording_ci95"]))
    dep = data["deployed_models_points"]
    for name,s,v in (("stream_navtest_v1","TEST","v1.1"),("stream_navtest_v2","TEST","v2.2"),("stream_navhard","NAVHARD","v2.2")):
        check(dep[name],100*read(RESUME/"stream-agent"/s/"opened.json")["results"][v]["score"])
    check(dep["independent_navhard"],100*read(RESUME/"augmented-api/full/opened.json")["score"])
    for label,version in (("v1","v1.1"),("v2","v2.2")):
        pairs = read(RESUME/"native-audit/world4scorer-opened"/("opened-"+version+".json"))["paired"]
        official = [pairs["online_minus_base"]["score"]["IL"]]+[pairs[n+"_minus_base"]["score"]["arm"] for n in PUBLIC[1:]]
        check(data["public_planner_points"][label],100*np.array(official))
    truth = {"audited_windows":6876,"all_edges_exact":6700,"all_64_initials_same":5547,
             "certified_nonbase":489,"ordinary_three_step_matches_online_on_exact":6639}
    if data["public_planner_certificate"]!=truth:
        raise ValueError("Recomputed finite-set results differ from the verified controls")


README = """# Reproducing the numerical planning-memory results

Extract the directory, install NumPy if needed, and run `python -I -B verify.py` in it. The program only reads its neighboring files and prints JSON. No network or accelerator is needed. The version of the paper and hashes of every native score source are recorded in manifest.json.

The score input contains row-level scalar outputs from the pinned native driving evaluators. There are 15,859 independent confirmation requests, 12,146 NAVTEST requests, and 5,912 NavHard requests. The latter include their 225 two-stage groups, paired branches, and per-policy weights. The verifier reconstructs each two-stage group as the mean over its two matched first-stage scores times their respective weighted continuation scores. Each group then contributes equally. Anonymous recording numbers are local to each split.

For the paper's matched reconstruction, all arms share branch starts at the same strength, except the explicitly unflagged control. The five columns are the visual base, reconstructed base, exact preceding base, previously issued recurrent action, and the unflagged reconstruction. Additional columns on NAVTEST and NavHard contain the deployed streaming policy at beta 0.04. The seventh NavHard column is the independent, perturbation-trained deployed policy at beta 0.005. The regular and hard deployment heads are identified separately in the output. Native input scores use fractions. Output scores and differences use points, and recovery ratios use percent.

Source-recording bootstrap draws use seed 20261202. The contrast of the two increments uses 2,000 draws; pairwise estimates and the gain-recovery ratios use 6,000. Each resampled recording contributes all of its observed requests or official groups. Only positive recurrent-gain denominators enter the recovery-ratio interval. The score increment that restores a missing observation and the one that restores the issued command use the same current menus and scores.

The public planner columns are base, one-step, two-step, three-step and true online. The two native scorers evaluate the same submitted plans. For 6,876 windows, the input includes the 64-entry decision maps for three consecutive transitions and the per-edge number of physical compatibility comparisons that differed in the local versus native audit. The verifier composes the maps from all 64 starting commands and counts singleton endpoints, including endpoints that differ from the current base.

This numerical supplement recomputes aggregates and diagnostic claims from frozen native row scores and transitions. Re-encoding sensor imagery, training the VLA, simulating vehicle tracks, and independently evaluating each physical threshold require the full project and source datasets. The archive contains derived numbers and integer branch indices. It is an internal research handoff.
"""


def main():
    arrays,source = collect()
    with TemporaryDirectory(dir=ROOT/"cache",prefix="numeric-supplement-") as temp:
        folder = Path(temp)
        np.savez_compressed(folder/"native-arrays.npz",**arrays)
        shutil.copyfile(ROOT/"src/portable_replanning_checks.py",folder/"verify.py")
        (folder/"README.md").write_text(README)
        meta = {"paper_sha256":sha(OUT/"manuscript.pdf"),"arrays_sha256":sha(folder/"native-arrays.npz"),
                "regular_policy_order":REFS,"public_planner_policy_order":PUBLIC,"source_sha256":source}
        atomic_json(folder/"manifest.json",meta)
        filename = OUT/"numerical-reproduction.zip"
        pending = filename.with_suffix(".pending")
        with ZipFile(pending,"w",compression=ZIP_DEFLATED,compresslevel=6) as archive:
            for name in ("README.md","verify.py","manifest.json","native-arrays.npz"):
                entry=ZipInfo(name,date_time=(2026,12,4,0,0,0))
                entry.external_attr=0o644<<16
                archive.writestr(entry,(folder/name).read_bytes(),compress_type=ZIP_DEFLATED)
        isolated = folder/"unpacked"
        with ZipFile(pending) as archive:
            archive.extractall(isolated)
        process = subprocess.run([sys.executable,"-I","-B",str(isolated/"verify.py")],cwd=isolated,
                                 check=True,capture_output=True,text=True,env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})
        result=json.loads(process.stdout)
        verify_output(result)
        pending.replace(filename)
        atomic_json(OUT/"numerical-reproduction.json",{"status":"PASS","paper_sha256":meta["paper_sha256"],
                    "source_digests":len(source),"bytes":filename.stat().st_size,"zip_sha256":sha(filename),
                    "extracted_execution":"isolated Python -I -B, NumPy only","recomputed":result})
        print(filename,filename.stat().st_size,len(source),result["deployed_models_points"],flush=True)


if __name__=="__main__":
    main()
