"""Stage public TRAIN rows into separate immutable evidence and discovery files."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np

from high_return_graph_core import (Geometry, NULL_KEYS, canonical_sites, digest_array, endpoint_counts,
                                    nearest_neighbors, partition)


TASK = Path(__file__).resolve().parents[1]
CONTRACT = TASK / "research/high-return-graph-contract.md"
CONTRACT_SHA256 = "69f3b531873ada849aef7bac45b3c89adf087a66be2bcbfc70a7c2dbf350b3cb"
PANEL = TASK / "runtime/public_planner_teacher/value/panel512.json"
PANEL_SHA256 = "e202719b72d1f4f610bc8f3ca7b328bad649d723f168a441012b4af194d22bb7"
CORPUS = TASK / "runtime/corpus-raw/TRAIN"
PLAN = TASK / "runtime/raw_vlm_causal_v1/TRAIN/plan.json"
V1 = TASK / "results/dawam-v1-pack"
V2 = TASK / "results/drivesuprim-pack"
SMOKE_ROWS = (0, 170, 340, 511)
SCRIPT_FILES = ("high_return_graph.py", "high_return_graph_core.py", "high_return_graph_data.py",
                "adaptive_metric_data.py", "score_pack.py", "score_v1_pack.py")


def root_for(mode):
    return TASK/"runtime"/("high-return-graph-smoke" if mode=="smoke" else "high-return-graph-public")


def sha(path):
    with path.open("rb") as f:
        return sha256_stream(f)


def sha256_stream(f):
    h=sha256()
    for part in iter(lambda:f.read(1<<20),b""): 
        h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False,sort_keys=True)+"\n")


def checked(path,signature=None):
    actual=sha(path)
    if signature is not None and actual!=signature:
        raise ValueError(f"Frozen file digest no longer matches: {path}")
    return actual


def source_digests():
    return {f"src/{n}":sha(TASK/"src"/n) for n in SCRIPT_FILES}


def np_file(path):
    return np.load(path,mmap_mode="r",allow_pickle=False)


def stage_identities(mode):
    sources={str(PANEL.relative_to(TASK)):checked(PANEL,PANEL_SHA256)}
    data=read(PANEL)
    if (data["status"], data["split"], data["size"], data["recordings"], len(data["sample"])) != (
            "FROZEN_BEFORE_PLANS_OR_SCORES","TRAIN",512,130,512):
        raise ValueError("Expected the registered 512 TRAIN identities")
    sources[str(PLAN.relative_to(TASK))]=checked(PLAN,data["source_train_plan_sha256"])
    roster=[{k:row[k] for k in ("token","session","index","corpus_row")} for row in data["sample"]]
    counts=Counter(row["session"] for row in roster)
    if len({r["token"] for r in roster})!=512 or len({r["index"] for r in roster})!=512 or counts!=data["recording_quotas"]:
        raise ValueError("Registered TRAIN identity or recording quotas changed")
    roster=[roster[i] for i in SMOKE_ROWS] if mode=="smoke" else roster
    corpus=read(CORPUS/"complete.json")
    if (corpus["split"],corpus["rows"],corpus["is_full"],corpus["plan_sha256"]) != (
            "TRAIN",85813,True,data["source_train_plan_sha256"]):
        raise ValueError("Expected shared complete TRAIN identity")
    sources[str((CORPUS/"complete.json").relative_to(TASK))]=sha(CORPUS/"complete.json")
    join={f:np_file(CORPUS/f"{f}.npy") for f in ("token","index","session","label_row")}
    for name in join:
        path=CORPUS/f"{name}.npy"
        sources[str(path.relative_to(TASK))]=checked(path,data["identity_sha256"].get(name))
    for row in roster:
        p=row["corpus_row"]
        if not 0<=p<85813 or (join["token"][p],join["session"][p],join["index"][p])!=(row["token"],row["session"],row["index"]):
            raise ValueError("The preregistered token no longer matches the same TRAIN corpus row")
        row["label_row"]=int(join["label_row"][p])
    return roster,sources


def load_training_sources(roster):
    from score_pack import PackedDriveSuprim, label_proxy
    from score_v1_pack import ARCHIVE_HASH, METRICS

    bank=PackedDriveSuprim(V2)
    r1=read(V1/"complete.json")
    r2=read(V2/"complete.json")
    if (r1["status"]!="complete" or r1["archive_sha256"]!=ARCHIVE_HASH or tuple(r1["metric_names"])!=METRICS
            or r1["v2_index_sha256"]!=r2["tokens_sha256"] or r1["split_rows"]!=bank.split_rows
            or r1["vocabulary_sha256"]!=bank.protocol["vocabulary_sha256"]):
        raise ValueError("Public label releases do not align")
    sources={}
    for path in (V1/"complete.json",V2/"complete.json",V2/"protocol.json",V2/"vocab_10hz.npy"):
        sources[str(path.relative_to(TASK))]=sha(path)
    sources[str((V1/"tokens.npy").relative_to(TASK))]=checked(V1/"tokens.npy",r1["files_sha256"]["tokens.npy"])
    sources[str((V2/"tokens.npy").relative_to(TASK))]=checked(V2/"tokens.npy",r2["tokens_sha256"])
    tokens=np_file(V1/"tokens.npy")
    train_count=bank.split_rows["TRAIN"]
    if not np.array_equal(tokens[:train_count],bank.tokens[:train_count]):
        raise ValueError("Public sources disagree on the original TRAIN index")
    if any(not 0<=r["label_row"]<train_count or bank.tokens[r["label_row"]]!=r["token"] for r in roster):
        raise ValueError("The same index must name the same scene in both public returns")
    label_v1=np_file(V1/"TRAIN.npy")
    if label_v1.shape!=(train_count,8192,len(METRICS)) or label_v1.dtype!=np.float16:
        raise ValueError("Changed published v1 layout")
    n=len(roster)
    raw1=np.empty((n,8192),dtype=np.float16)
    raw2=np.empty((n,8192,len(bank.metric_names)),dtype=np.float16)
    touched={}
    locations=np.array([r["label_row"] for r in roster],dtype=np.int64)
    v2_block_ids = locations//bank.block_size
    for blk in np.unique(v2_block_ids):
        select=np.flatnonzero(v2_block_ids==blk)
        ids=locations[select]
        name=f"TRAIN.{blk:06d}"
        touched[name]=r2["blocks"][name]["data_sha256"]
        raw1[select]=label_v1[ids,:,METRICS.index("score")]
        raw2[select]=bank._block("TRAIN",int(blk))[ids % bank.block_size]
    scores=np.stack((raw1.astype(np.float32),label_proxy(raw2)),axis=-1)
    poses=np.ascontiguousarray(bank.poses_2hz,dtype=np.float64)
    if scores.shape!=(n,8192,2) or poses.shape!=(8192,8,3) or not np.isfinite(poses).all():
        raise ValueError("Malformed 8,192 sampled scene/action support")
    if not np.isfinite(scores).all() or scores.min()<0 or scores.max()>1:
        raise ValueError("Public TRAIN returns are outside the frozen [0,1] support")
    witnesses=dict(selected_v1_scalar_fp16_sha256=digest_array(raw1),
                   selected_v2_components_fp16_sha256=digest_array(raw2),
                   original_v1_declared_train_file_sha256=r1["files_sha256"]["TRAIN.npy"],
                   original_v2_declared_train_block_hashes=touched,
                   source_hash_checks="verified actual release metadata, vocab, indices and addressed label bytes")
    return poses,scores,sources,witnesses


def build_geometry(out,poses):
    from adaptive_metric_data import embed

    points=embed(poses)
    canonical,repmap,duplicates=canonical_sites(points)
    halves=partition(canonical)
    keys={"rep_map":repmap}
    metadata={}
    for half,ids in halves.items():
        p,raw=points[ids],poses[ids]
        neighbors=nearest_neighbors(p,ids,8)
        g=Geometry(ids,p,raw,neighbors)
        for k,x in (("ids",ids),("points",p),("poses",raw),("neighbors",neighbors)):
            keys[f"{half}_{k}"]=x
        metadata[half]={"node_count":len(ids),"full_components":int(g.full_count),
                        "endpoint_close_unordered_pairs":endpoint_counts(raw[:,-1,:2]),
                        "endpoint_cells_used":int(len(np.unique(g.cells))),
                        "endpoint_cutpoints_m":g.cell_edges.tolist()}
    xy=poses[:,:,:2].reshape(len(poses),-1)
    metadata["distinct_input_xy_paths"]=len(np.unique(xy,axis=0))
    metadata["exact_duplicate_geometry_clusters"]=[x.tolist() for x in duplicates]
    metadata["duplicate_ids_removed"]=len(poses)-len(canonical)
    metadata["endpoint_close_thresholds_m"]=[.10,.50,1.0]
    if np.intersect1d(halves["A"],halves["B"]).size or len(np.unique(points[np.r_[halves["A"],halves["B"]]],axis=0)) != len(canonical):
        raise ValueError("A geometry station was reused across halves")
    np.savez(out/"geometry.npz",**keys)
    return halves,duplicates,metadata


def bundle_geometry(path):
    with np.load(path,allow_pickle=False) as data:
        geoms={half:Geometry(*(data[f"{half}_{k}"] for k in ("ids","points","poses","neighbors")))
              for half in ("A","B")}
        ids=np.concatenate(tuple(g.ids for g in geoms.values()))
        points=np.concatenate(tuple(g.points for g in geoms.values()))
        if len(ids)!=len(np.unique(ids)) or len(points)!=len(np.unique(points,axis=0)):
            raise ValueError("Non-independent half geometry")
        expected=partition(ids)
        if any(not np.array_equal(expected[half],g.ids) or g.neighbors.shape[1]!=8 for half,g in geoms.items()):
            raise ValueError("The sealed A/B assignment or 8-neighbor construction changed")
    return geoms


def prepare(mode):
    start=monotonic()
    path=root_for(mode)
    if path.exists():
        raise FileExistsError(path)
    checked(CONTRACT,CONTRACT_SHA256)
    roster,identity=stage_identities(mode)
    poses,scores,source,values=load_training_sources(roster)
    with tempfile.TemporaryDirectory(dir=path.parent,prefix=f".{path.name}-") as temp:
        out=Path(temp)
        halves,dup,geometry=build_geometry(out,poses)
        for h,ids in halves.items():
            np.savez(out/f"scores-{h}.npz",original_ids=ids,scores=np.ascontiguousarray(scores[:,ids,:]))
        # Duplicate reporting is revealed only with both predictions. It cannot inform either half.
        copy_spread=[]
        for ids in dup:
            seen=scores[:,ids,:]
            q=seen.mean(axis=-1)
            copy_spread.append(dict(original_ids=ids.tolist(),representative=int(ids.min()),
                                    max_v1_v2_diff=np.ptp(seen,axis=1).max(axis=0).tolist(),
                                    max_q_range=float(np.ptp(q,axis=1).max()),
                                    rows_with_nonidentical_scores=int(np.any(np.ptp(seen,axis=1)>0,axis=1).sum())))
        write(out/"duplicate-audit.json",copy_spread)
        public_roster=[{k:row[k] for k in ("token","session","index")} for row in roster]
        write(out/"roster.json",public_roster)
        files=("geometry.npz","roster.json","scores-A.npz","scores-B.npz","duplicate-audit.json")
        seal=dict(status="FROZEN_TRAIN_GEOMETRY_AND_SEPARATE_LABEL_FILES",mode=mode,split="TRAIN",rows=len(roster),
                  recordings=len({row["session"] for row in roster}),contract_sha256=CONTRACT_SHA256,
                  code_sha256=source_digests(),files_sha256={file:sha(out/file) for file in files},
                  intake_sources_sha256={**identity,**source},label_checks=values,geometry=geometry,
                  null_seed_roots=list(NULL_KEYS),raw_label_index_rows=[r["label_row"] for r in roster],
                  wall_s=monotonic()-start)
        write(out/"INPUTS.json",seal)
        out.rename(path)
    print(f"Frozen {len(roster)} {mode} TRAIN rows and two separate label files in {seal['wall_s']:.3f}s",flush=True)


def read_input_seal(root,mode):
    binding=read(root/"INPUTS.json")
    if (binding["status"],binding["mode"],binding["split"],binding["contract_sha256"],binding["rows"])!=(
            "FROZEN_TRAIN_GEOMETRY_AND_SEPARATE_LABEL_FILES",mode,"TRAIN",CONTRACT_SHA256,4 if mode=="smoke" else 512):
        raise ValueError("Existing inputs belong to a different sealed panel")
    if binding["code_sha256"]!=source_digests() or tuple(binding["null_seed_roots"])!=NULL_KEYS:
        raise ValueError("The code or seed identity has changed since preparation")
    return binding


def verify_member(root,binding,name):
    return checked(root/name,binding["files_sha256"][name])


def score_file(root,binding,half,geometry):
    path=f"scores-{half}.npz"
    verify_member(root,binding,path)
    with np.load(root/path,allow_pickle=False) as archive:
        ids=archive["original_ids"]
        scores=archive["scores"]
    if not np.array_equal(ids,geometry.ids) or scores.shape!=(binding["rows"],len(ids),2) or scores.dtype!=np.float32:
        raise ValueError("Label shard and disjoint half binding mismatch")
    if not np.isfinite(scores).all() or scores.min()<0 or scores.max()>1:
        raise ValueError("Committed label table no longer has valid native/proxy scalars")
    return scores
