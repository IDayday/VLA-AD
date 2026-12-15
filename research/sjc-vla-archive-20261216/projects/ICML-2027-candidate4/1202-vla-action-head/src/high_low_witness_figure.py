"""Select, independently recheck and visualize the locked v1 median witness."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


TASK = Path(__file__).resolve().parents[1]
FULL = TASK / "runtime/high-low-witness-full/groups-04"
RECORD = TASK / "records/high-low-witness-illustration.json"
PAPER = TASK / "paper/figures/high-low-real-example.pdf"
REPORT = TASK.parent / "doc/work-output/1202-vla-action-head/high-low-real-example.svg"
PREVIEW = TASK / "runtime/high-low-witness-figure"
ROLES = ("high_1", "high_2", "low")
COLORS = ("#285fa9", "#087b64", "#b05c16")
MARKERS = ("o", "s", "^")
SYMBOLS = ("H1", "H2", "L")
FONT = Path("/mnt/workspace/latex-tools/texlive/2026/texmf-dist/fonts/opentype/public/fandol/FandolHei-Regular.otf")


def digest(path):
    with Path(path).open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    h = sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def pick():
    from high_low_witness_data import CONTRACT_SHA256

    path = FULL / "summary.json"
    merged = read(path)
    if (merged["status"], merged["contract_sha256"], merged["scenes"], merged["source_recordings"]) != (
            "COMPLETE_INDEPENDENTLY_VERIFIED_TRAIN_ONLY", CONTRACT_SHA256, 2048, 130):
        raise ValueError("Expected the complete independently verified TRAIN panel")
    v1 = merged["versions"]["v1"]
    positives, seen = [], set()
    for rel, signature in sorted(merged["groups"].items()):
        directory = TASK / rel
        marker = directory / "verified.json"
        if directory.parent != FULL or digest(marker) != signature:
            raise ValueError("Changed verified group")
        receipt = read(marker)
        raw = directory / "witnesses.jsonl.gz"
        if (receipt["status"] != "VERIFIED_TRAIN_ONLY" or receipt["contract_sha256"] != CONTRACT_SHA256
                or digest(raw) != receipt["witnesses_sha256"] or digest(directory/"solved.json") != receipt["solved_sha256"]):
            raise ValueError("Changed group-level witness sources")
        for row in receipt["rows"]:
            token = row["token"]
            if token in seen:
                raise ValueError("Duplicate scene in verified groups")
            seen.add(token)
            out = row["protocols"]["v1"]
            if out["strongest_positive_pair"]:
                positives.append((out["strongest_pair_lower"], token, raw, marker, row))
    if (len(seen), len(positives), v1["any_two_edge_witness"]["numerator"]) != (2048, 19, 19):
        raise ValueError("Unexpected v1 positive roster")
    if {row[1] for row in positives} != set(v1["positive_pairs_with_figure_identity_available"]):
        raise ValueError("Figure eligibility differs from the frozen summary")
    positives.sort(key=lambda item: item[:2])
    return merged, path, positives, positives[len(positives)//2]


def actual_front(job):
    import pickle
    import sys

    from features_data import NAVSIM_INDEX
    from high_low_witness_data import MENU

    menu = MENU / "TRAIN.npz"
    i = job["row"]
    with np.load(menu, allow_pickle=False) as panel:
        if (str(panel["tokens"][i]), str(panel["sessions"][i]), int(panel["pair_id"][i])) != (
                job["token"], job["session"], job["pair_id"]):
            raise ValueError("The original menu observation identity changed")
        source_index, log = int(panel["indices"][i]), str(panel["logs"][i])
        command = panel["aux"][i,12:16].tolist()
        speed = float(panel["aux"][i,16])
    index = read(NAVSIM_INDEX)
    frame_ref = index["rows"][source_index]
    if (source_index not in index["indices"]["TRAIN"] or
            (frame_ref["global_index"], frame_ref["token"], frame_ref["session"], frame_ref["log_name"], frame_ref["population"])
            != (source_index, job["token"], job["session"], log, "TRAIN")):
        raise ValueError("The original observation must identify the same TRAIN anchor and log")
    raw_path = Path(frame_ref["raw_path"])
    if int(np.__version__.split(".")[0]) < 2:
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    with raw_path.open("rb") as stream:
        frame = pickle.load(stream)[frame_ref["frame_index"]]
    if frame["token"] != job["token"]:
        raise ValueError("The raw camera frame has a different anchor token")
    relative = Path(frame["cams"]["CAM_F0"]["data_path"])
    root = Path(frame_ref["sensor_root"]).resolve()
    path = (root/relative).resolve()
    if len(relative.parts)!=3 or relative.parts[:2]!=(log,"CAM_F0") or not path.is_relative_to(root):
        raise ValueError("Expected the synchronized front camera in the same recording")
    with Image.open(path) as image:
        width,height=image.size
        image.verify()
    return dict(source_index=source_index,log=log,source_frame=int(frame_ref["frame_index"]),
                frame_timestamp_us=int(frame["timestamp"]),camera="CAM_F0",camera_relative_path=str(relative),
                original_image=str(path),original_image_sha256=digest(path),width_px=width,height_px=height,
                raw_log=str(raw_path),raw_log_sha256=digest(raw_path),navsim_index=str(NAVSIM_INDEX),
                navsim_index_sha256=digest(NAVSIM_INDEX),forward_speed_mps=speed,navigation_onehot=command)


def freeze_figure_evidence():
    from high_low_witness_data import GAP, TOL, box, load_group, proof_rows, put
    from high_low_witness_verify import as_ld, checked_bound, replay_edges, verified_scene

    summary, summary_path, eligible, selected = pick()
    strength, token, raw, marker, selected_row = selected
    binding = read(marker)
    group = binding["provenance"]["group"]
    jobs, repro = load_group(group, 4)
    if repro!=binding["provenance"]:
        raise ValueError("Independent source replay disagrees with the selected group")
    job, = (r for r in jobs if r["token"]==token)
    row, = (r for r in proof_rows(raw) if r["token"]==token)
    if verified_scene((job,row))!=selected_row:
        raise ValueError("Independent selected-scene verification changed")
    protocol = row["protocols"]["v1"]
    pair = protocol["strongest_pair"]
    if pair["state"]!="infeasible" or pair["lower_bound"]!=strength or protocol["minimum_category"]!="two_same_low":
        raise ValueError("Selected scene lacks the exact two-edge certificate")
    actions = pair["actions"]
    low = pair["low_position"]
    hi = pair["high_positions"]
    norm, intercept, hp, lp, _ = replay_edges(job["points"],job["scores"]["v1"])
    active = [int(np.flatnonzero((hp==h)&(lp==low)).item()) for h in hi]
    a,b = norm[active],intercept[active]
    outer = tuple(map(as_ld,box()))
    raw_bound = checked_bound(a,b,pair["weights"],*outer)
    w = as_ld(pair["weights"])
    w /= w.sum()
    mixed = w @ a
    supports = np.maximum(mixed*outer[0],mixed*outer[1])
    if min(actions[p]["native_return"]["v1"]-actions["low"]["native_return"]["v1"] for p in ROLES[:2])<GAP:
        raise ValueError("The two archived comparisons fail the locked return gap")
    verify_gap = abs(raw_bound-as_ld(pair["lower_raw"]))
    if verify_gap>1e-9 or raw_bound<=TOL:
        raise ValueError("Failed long-double certificate reconstruction")
    camera = actual_front(job)
    if camera["navigation_onehot"] != [1.,0.,0.,0.]:
        raise ValueError("The underlying navigation command identity changed")
    v1=summary["versions"]["v1"]
    doc=dict(status="MEDIAN_V1_SAME_LOW_TRAIN_WITNESS_VERIFIED",split="TRAIN",
             selection=dict(statistic="ascending strongest guarded lower bound with token as secondary key",
                            ordinal_one_based=len(eligible)//2+1,positive_scene_count=len(eligible),
                            all_scene_count=summary["scenes"],selected_token=token,
                            candidate_roster=[dict(token=t,guarded_lower_bound=v) for v,t,*_ in eligible]),
             identity={k:job[k] for k in ("row","token","session","pair_id")},camera=camera,
             actions=actions,trajectory=dict(interval_s=.5,future_poses=8,horizon_s=4.,
                                              columns=["forward_x_m","left_y_m","heading_rad"],
                                              origin_inserted_for_XY_plot=[0.,0.]),
             certificate=dict(guarded_lower_bound=strength,raw_lower_bound=pair["lower_raw"],
                              guarded_upper_bound=pair["upper_bound"],
                              independent_longdouble=np.format_float_positional(raw_bound,precision=22),
                              independent_absolute_error=float(verify_gap),normal_mixture_weights=pair["weights"],
                              original_pair_primal=pair["primal"],normal_by_edge=np.asarray(a,dtype=float).tolist(),
                              intercept_by_edge=np.asarray(b,dtype=float).tolist(),mixed_normal=np.asarray(mixed,dtype=float).tolist(),
                              box_low=outer[0].astype(float).tolist(),box_high=outer[1].astype(float).tolist(),
                              mixed_rhs=float(w@b),box_support=float(supports.sum()),box_speed_cap_mps=38.,
                              minimum_category=protocol["minimum_category"],
                              global_top_lp_slack=protocol["historical"]["slack"],physical_coordinates=32),
             population=dict(full_top_v1_certified=v1["original_full_top"]["numerator"],
                             v1_multiple_low_conflicts=v1["minimum_category"]["multiple_lows"]["all"]["numerator"]),
             sources=dict(contract_sha256=summary["contract_sha256"],summary=str(summary_path),summary_sha256=digest(summary_path),
                          witness_archive=str(raw),witness_archive_sha256=digest(raw),verified_group=str(marker),
                          verified_group_sha256=digest(marker),original_design=summary["design"],
                          replay_sources=repro["source_sha256"],figure_source_sha256=digest(Path(__file__))))
    if RECORD.exists():
        if read(RECORD)!=doc:
            raise ValueError("The existing figure evidence no longer exactly matches the independent replay")
    else:
        put(RECORD,doc)
    print(f"{token} median {doc['selection']['ordinal_one_based']}/{len(eligible)} | guarded {strength:.15f}",flush=True)


def draw_language(info, language):
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch

    zh = language == "zh"
    font = FontProperties(fname=FONT) if zh else FontProperties(family="DejaVu Sans")
    ink, muted, rule = "#1e303b", "#435966", "#cfdae0"
    figure=plt.figure(figsize=(8.8,3.70),facecolor="white")
    text = lambda x,y,s,**kw:figure.text(x,y,s,fontproperties=font,color=kw.pop("color",ink),**kw)
    title="同一个低分动作，两条无法同时满足的近优比较" if zh else "Two ranking comparisons against one low-return command conflict"
    text(.038,.939,title,fontsize=15.2,weight="bold",va="center")
    text(.039,.875,"NAVSIM TRAIN · 原生 v1 PDMS · 19 个阳性中的中位场景" if zh else
         "NAVSIM TRAIN   /   Native v1 PDMS   /   Median of 19 positive scenes",
         fontsize=9.2,color=muted,va="center")
    headings=("同帧前视相机","候选轨迹的等比例俯视图","原生 v1 PDMS") if zh else (
              "Same-frame front camera","Candidate trajectories in ego XY","Native v1 PDMS")
    for x,label in zip((.038,.417,.797),headings,strict=True):
        text(x,.791,label,fontsize=10.6,weight="bold",va="center")
    camera=info["camera"]
    source=Path(camera["original_image"])
    if digest(source)!=camera["original_image_sha256"]:
        raise ValueError("The image now differs from the verified camera")
    with Image.open(source) as image:
        im=image.convert("RGB")
        im.thumbnail((1160,680),Image.Resampling.LANCZOS)
        camera_pixels=np.asarray(im)
    cam=figure.add_axes((.038,.299,.328,.438),anchor="N")
    cam.imshow(camera_pixels)
    cam.set_axis_off()
    speed=camera["forward_speed_mps"]
    text(.038,.251,(f"当前帧   ·   纵向车速 {speed:.2f} m/s   ·   左转指令" if zh else
         f"Current frame   ·   {speed:.2f} m/s forward   ·   Left turn"),fontsize=8.2,color=muted)

    ax=figure.add_axes((.417,.296,.332,.464))
    ax.set(xlim=(-1.3,24.8),ylim=(-1.35,15.75),xticks=[0,5,10,15,20],
           yticks=[0,5,10,15],aspect="equal",adjustable="box")
    ax.set_xlabel("前向 x（米）" if zh else "Forward x (m)",fontproperties=font,fontsize=9,labelpad=2)
    ax.set_ylabel("左向 y（米）" if zh else "Left y (m)",fontproperties=font,fontsize=9,labelpad=2)
    ax.set_axisbelow(True)
    ax.grid(color=rule,lw=.55,alpha=.68)
    ax.tick_params(axis="both",length=0,labelsize=8,pad=3,colors=muted)
    ax.spines[["top","right"]].set_visible(False)
    for side in ("left","bottom"):
        ax.spines[side].set_color(rule)

    curves=[np.vstack(([0.,0.],np.asarray(info["actions"][role]["pose_ego_8x3"])[:,:2])) for role in ROLES]
    for i,(xy,color,mark) in enumerate(zip(curves,COLORS,MARKERS,strict=True)):
        ax.plot(xy[:,0],xy[:,1],marker=mark,markevery=slice(1,None),linestyle="--" if i==2 else "-",
                color=color,lw=1.85,ms=3.4,mew=.5,zorder=4-i)
        if i:
            ax.annotate(SYMBOLS[i],xy[-1],xytext=(0,-7) if i==1 else (5,-3),textcoords="offset points",
                        ha="left",va="center",fontsize=8.4,color=color,weight="bold")
    ax.plot(0,0,marker="o",color=ink,ms=4.1,zorder=8)
    ax.annotate("t=0",(0,0),xytext=(7,12),textcoords="offset points",fontsize=7.7,color=muted)
    inset=ax.inset_axes([.072,.591,.321,.307])
    inset.set_facecolor("#f6f9fc")
    xy=curves[0]
    inset.plot(xy[:,0],xy[:,1],color=COLORS[0],marker=MARKERS[0],ms=2.45,lw=1.12)
    inset.plot(0,0,marker="o",color=ink,ms=2.65)
    inset.set(xlim=(-.07,.64),ylim=(-.13,.13),xticks=[0,.5],yticks=[],aspect="equal")
    inset.tick_params(axis="x",length=0,pad=1,labelsize=6.5,colors=muted)
    for sp in inset.spines.values():
        sp.set_color(rule)
        sp.set_linewidth(.55)
    inset.set_title("H1 局部（米）" if zh else "H1 detail (m)",fontproperties=font,fontsize=7.6,pad=2,color=COLORS[0])

    score=figure.add_axes((.797,.365,.167,.374))
    score.set(xlim=(0,1),ylim=(0,1))
    score.set_axis_off()
    for y,role,color,mark,symbol in zip((.83,.606,.382),ROLES,COLORS,MARKERS,SYMBOLS,strict=True):
        entry=info["actions"][role]
        score.plot(.052,y,marker=mark,color=color,ms=5.6,clip_on=False)
        score.text(.145,y-.002,f"{symbol}  #{entry['bank_id']}",fontsize=9.45,weight="bold",color=color,va="center")
        score.text(.97,y-.002,f"{100*entry['native_return']['v1']:.0f}",fontsize=13.3,weight="bold",color=ink,ha="right",va="center")
        score.hlines(y-.104,.018,.98,lw=.60,color=rule)
    score.text(.97,.975,"0–100",ha="right",fontsize=7.0,color=muted)
    badge=FancyBboxPatch((.0,.013),1.,.216,boxstyle="round,pad=0.03,rounding_size=0.06",
                         fc="#edf4f7",ec="none",clip_on=False)
    score.add_patch(badge)
    score.text(.06,.162,"至少一条比较的违约" if zh else "One ranking deficit",
               fontproperties=font,fontsize=7.55,color=muted,va="center")
    score.text(.06,.065,rf"$\geq {info['certificate']['guarded_lower_bound']:.4f}$",
               fontsize=10.5,color=ink,va="center",weight="bold")

    figure.add_artist(Line2D((.038,.965),(.204,.204),transform=figure.transFigure,color=rule,lw=.82))
    n=info["selection"]["positive_scene_count"]
    count=info["selection"]["all_scene_count"]
    many=info["population"]["v1_multiple_low_conflicts"]
    total=info["population"]["full_top_v1_certified"]
    text(.038,.153,(f"{n:,} / {count:,} 个 TRAIN 场景有同一低项的两边矛盾。{total:,} 个整体近优排序矛盾中，{many:,} 个涉及多个低项。" if zh else
         f"{n:,} / {count:,} TRAIN scenes have two conflicting comparisons against one low action. {many:,} / {total:,} full conflicts involve multiple lows."),
         fontsize=9.15)
    text(.038,.085,("每条轨迹有 8 个未来点，间隔 0.5 秒。归一化下界来自 32 维坐标与 38 m/s 物理外盒的两条比较。" if zh else
         "Eight future poses per command, spaced by 0.5 s. The normalized ranking bound uses 32-D coordinates and the 38 m/s box."),
         fontsize=8.45,color=muted)
    return figure


def render():
    os.environ["MPLCONFIGDIR"]=str(PREVIEW/"mpl-config")
    PREVIEW.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not FONT.is_file():
        raise RuntimeError(f"Missing read-only Chinese font: {FONT}")
    info = read(RECORD)
    if info["status"]!="MEDIAN_V1_SAME_LOW_TRAIN_WITNESS_VERIFIED" or info["sources"]["figure_source_sha256"]!=digest(Path(__file__)):
        raise ValueError("Generate matching verified figure evidence before rendering")
    matplotlib.rcParams.update({"pdf.fonttype":42,"svg.fonttype":"path","svg.hashsalt":"high-low-witness-real-v1",
                                 "font.family":"DejaVu Sans","mathtext.fontset":"dejavusans"})
    en=draw_language(info,"en")
    en.savefig(PAPER,dpi=230,metadata={"Title":"Two ranking comparisons against one low-return command conflict",
                                     "Creator":"Matplotlib","CreationDate":None,"ModDate":None})
    en.savefig(PREVIEW/"preview-en.png",dpi=180)
    plt.close(en)
    cn=draw_language(info,"zh")
    cn.savefig(REPORT,dpi=200,metadata={"Title":"同一个低分动作，两条近优比较","Date":None})
    cn.savefig(PREVIEW/"preview-zh.png",dpi=180)
    plt.close(cn)
    note=dict(status="PUBLISHED_VERIFIED_FIGURES",figure_evidence_sha256=digest(RECORD),
              source_image_sha256=info["camera"]["original_image_sha256"],matplotlib=matplotlib.__version__,
              chinese_font_sha256=digest(FONT),
              outputs={str(p.relative_to(TASK.parent)):digest(p) for p in (PAPER,REPORT)})
    (PREVIEW/"rendered.json").write_text(json.dumps(note,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("verify","render"))
    stage=parser.parse_args().stage
    (freeze_figure_evidence if stage=="verify" else render)()
