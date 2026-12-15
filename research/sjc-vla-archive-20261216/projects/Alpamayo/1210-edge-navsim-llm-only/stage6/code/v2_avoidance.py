"""Test the handful of temporary offsets against actual road users and barriers."""
import argparse
import gc
from rescore import measure, scorer, BBCoordsIndex, SemanticMapLayer
from shapely import Point, distance
from shapely.affinity import translate
from reselect import EVIDENCE, REDO, gate, inputs
from v2_collect import INPUT, REC, ROOT, read, write, digest, collect, pd


def evidence(item):
    r=measure(item)
    assert r["lk"]==0
    path=scorer._centerline.linestring
    gains=[]
    hits=[]
    for t in range(1,31):
        center=Point(scorer._ego_coords[1,t,BBCoordsIndex.CENTER])
        if center.distance(path)<=.5 or scorer._drivable_area_map.is_in_layer(center,SemanticMapLayer.INTERSECTION):
            continue
        ref=path.interpolate(path.project(center))
        # Same time and heading. Change only the lateral placement of the ego box.
        actual=scorer._ego_polygons[1,t]
        baseline=translate(actual,ref.x-center.x,ref.y-center.y)
        obs=scorer._observation[t]
        actors=[obs[k] for k in obs.tokens if not k.startswith("red_light")]
        if not actors:
            continue
        here=float(distance(actual,actors).min())
        aligned=float(distance(baseline,actors).min())
        if aligned<=.50 and here-aligned>=.30:
            gains.append(here-aligned)
            hits.append(dict(step=t,center_clearance=aligned,actual_clearance=here))
    return dict(improved_frames=len(gains),largest_gain=max(gains,default=0.),evidence=hits)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.smoke:
        scores=collect(True)
        base=pd.read_pickle(ROOT/"work/qualified.pkl")
        d=gate(base[base.child.isin(scores.child)].join(scores.set_index("child"),on="child",validate="1:1"))
    else:
        d=inputs()
    ids=set(d.loc[d.lk_evidence.eq("avoidance_proxy") & d.eligible,"child"])
    rows=[item for item in read(INPUT) if item[0][2] in ids]
    if args.smoke:
        rows=rows[:3]
    print("avoiding",len(rows),flush=True)
    gc.collect()
    gc.freeze()
    cases={item[0][2]:evidence(item) for item in rows}
    print("supported",sum(r["improved_frames"]>=3 for r in cases.values()),flush=True)
    if not args.smoke:
        assert len(cases)==len(ids)
        write(EVIDENCE,dict(status="PASS",scores=digest(REDO),cases=cases))


if __name__=="__main__":
    main()
