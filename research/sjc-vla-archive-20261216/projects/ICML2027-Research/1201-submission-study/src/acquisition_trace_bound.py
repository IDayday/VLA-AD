"""Check the full-background single-source lower bound on the paid old native anchors."""
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import json

ROOT=Path(__file__).resolve().parents[1]
data_path=ROOT/"results/acquisition-trace-smoke.json"
x=json.loads(data_path.read_bytes())
ref_path=ROOT/x["source_native_receipt"]
if sha256(ref_path.read_bytes()).hexdigest()!=x["source_native_sha256"]:
    raise ValueError("reference receipt changed")
native=json.loads(ref_path.read_bytes())
target={(r["action"],r["world"]):r for r in native["rows"] if r["mode"]=="reactive"}
sources=[tuple(r["target"]) for r in x["results"]["within_action"]["rows"] if r["decision"]=="native_anchor"]
pairs={(tuple(p["source"]),tuple(p["target"])):p for p in x["posthoc_cross_ego_diagnostics"]}
edges=[]
for a,b in combinations(sources,2):
    d=pairs[a,b]
    if d["max_bg_center_displacement_m"]<=.01:raise ValueError("the purported clique is missing an edge")
    if target[a]["geometry_bit"] is not None or target[b]["geometry_bit"] is not None:
        raise ValueError("static pruning would remove the lower-bound witness")
    edges.append({"targets":[list(a),list(b)],"maximum_center_difference_m":d["max_bg_center_displacement_m"],
                  "first_sup_cm_step":d["first_bg_displacement_over_cm_step"]})
bad=[]
for (source,t),datum in pairs.items():
    if not datum["unsafe_replay_bit_equal"]:
        bit=target[t]["bit"]
        bad.append({"source":list(source),"target":list(t),"native_pass_bit":bit,"copied_background_pass_bit":1-bit})
result={"source_receipt_sha256":sha256(data_path.read_bytes()).hexdigest(),
        "scope":"single opened development scene, after the named static pruning; requires each remaining target receive a single full equal background rollout",
        "distinct_required_backgrounds":len(sources),"incompatibility_clique":edges,
        "paid_anchors_across_action":x["results"]["across_action"]["n_anchors"],
        "unsafe_cross_action_pairs":len(pairs),"unsafe_wrong_pairs":bad}
assert result["distinct_required_backgrounds"]==result["paid_anchors_across_action"]
(ROOT/"results/acquisition-trace-bound.json").write_text(json.dumps(result,indent=2)+"\n")
print(result["distinct_required_backgrounds"],len(bad),len(pairs))
