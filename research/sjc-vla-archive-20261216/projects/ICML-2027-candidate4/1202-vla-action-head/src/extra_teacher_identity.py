"""Read published token/recording identities only, with no trajectory or score access."""
import argparse
import json
from pathlib import Path

from public_planner_teacher import CONFIG, TASK, read, sha, stamp, write

SCENE_FILTER = "common/train_test_split/scene_filter"
AUTHOR = CONFIG / SCENE_FILTER
V2 = TASK.parents[1] / "ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/planning/script/config" / SCENE_FILTER
MAPPING = TASK.parents[1] / "Qwen-Drive/1126-batch1-baseline/resources/navhard-mapping.json"
BOUND = TASK / "runtime/raw_vlm_causal_v1"


def yaml_input(path):
    import yaml
    return yaml.load(path.read_bytes(), Loader=yaml.CSafeLoader)


def recording(log):
    return log.rsplit("_",2)[0]


def project(split):
    root = BOUND/split
    plan = read(root/"plan.json")
    out = {}
    paths = [root/"plan.json"]
    for block in plan["chunks"]:
        path = root/(block["name"]+".json")
        if sha(path)!=block["sha256"]:
            raise ValueError("Published test identity block changed")
        paths.append(path)
        for row in read(path):
            token = row["token"]
            if token in out:
                raise ValueError("Duplicate scene identity")
            out[token] = (row["log_name"],row.get("synthetic",False),row.get("session"))
    if len(out)!=plan["count"]:
        raise ValueError("Incomplete registered TEST split identity")
    return out,paths[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.resolve().parent!=TASK/"records" or not args.out.name.startswith("extra_teacher"):
        raise ValueError("Keep the identity receipt in records/extra_teacher*")
    auth = yaml_input(AUTHOR/"navtrain.yaml")
    tokens,logs = set(auth["tokens"]),set(auth["log_names"])
    recs = {recording(log) for log in logs}
    if (len(tokens),len(logs),len(recs))!=(103288,1192,162) or any(len(t)!=16 for t in tokens):
        raise ValueError("Unexpected author universe")
    test, test_path = project("TEST")
    hard, hard_path = project("NAVHARD")
    tests = {}
    sources = [AUTHOR/"navtrain.yaml",test_path,hard_path,MAPPING]
    test_logs = {v[0] for v in test.values()}
    test_rec = {recording(log) for log in test_logs}
    for token,(log,synthetic,session) in test.items():
        if len(token)!=16 or synthetic or recording(log)!=session:
            raise ValueError("Wrong NAVTEST recording or token")
    for protocol, root in (("v1",AUTHOR),("v2",V2)):
        meta = root/"navtest.yaml"
        t = yaml_input(meta)
        if set(t["tokens"])!=set(test) or set(t["log_names"])!=test_logs:
            raise ValueError(f"Registered split is not exactly official NAVTEST {protocol}")
        tests[protocol] = {"tokens":len(test),"source_logs":len(test_logs),"source_recordings":len(test_rec),
                           "author_token_overlap":len(tokens&test.keys()),"author_source_log_overlap":len(logs&test_logs),
                           "author_source_recording_overlap":len(recs&test_rec)}
        sources.append(meta)
    group_map = read(MAPPING)
    group_tokens, hard_orig, hard_logs = set(),set(),set()
    group_recordings = {}
    for name,(a,b,pairs) in group_map.items():
        selected = {a,b,*(x for pair in pairs for x in pair)}
        if group_tokens&selected or len(selected)!=2+2*len(pairs):
            raise ValueError("Invalid NAVHARD grouping")
        anchor_logs = {hard[x][0] for x in (a,b)}
        for token in selected-{a,b}:
            if len(token)!=17 or not hard[token][1]:
                raise ValueError("Expected a full synthetic second-stage scene key")
        for token in (a,b):
            if len(token)!=16 or hard[token][1]:
                raise ValueError("Expected a real recording-backed anchor")
        group_recordings[name] = {recording(log) for log in anchor_logs}
        group_tokens |= selected
        hard_orig.update((a,b))
        hard_logs |= anchor_logs
    if (len(group_map),len(hard_orig),len(hard))!=(225,450,5912) or group_tokens!=set(hard):
        raise ValueError("Official NAVHARD mapping has a changed membership")
    hard_recs = set.union(*group_recordings.values())
    result = {"author":{"tokens":len(tokens),"logs":len(logs),"recordings":len(recs)},
              "NAVTEST":tests,
              "NAVHARD":{"tokens":len(hard),"original_anchor_tokens":len(hard_orig),"groups":len(group_map),
                         "synthetic_tokens":len(hard)-len(hard_orig),"mapped_source_logs":len(hard_logs),
                         "mapped_source_recordings":len(hard_recs),"author_full_token_overlap":len(tokens&hard.keys()),
                         "author_source_log_overlap":len(logs&hard_logs),"author_source_recording_overlap":len(recs&hard_recs),
                         "groups_with_author_source_recording_overlap":sum(bool(v&recs) for v in group_recordings.values())},
              "NAVTEST_NAVHARD":{"full_token_overlap":len(test.keys()&hard.keys()),
                                "source_log_overlap":len(test_logs&hard_logs),
                                "source_recording_overlap":len(test_rec&hard_recs)},
              "sources":{str(path):sha(path) for path in sources},
              "source_tool_sha256":sha(Path(__file__)), "no_test_scores_or_project_tune_opened":True,
              "created_utc":stamp()}
    write(args.out,result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
