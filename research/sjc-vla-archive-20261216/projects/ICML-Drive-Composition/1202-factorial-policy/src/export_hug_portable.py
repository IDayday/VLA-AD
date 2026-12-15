"""Copy the checked, path-free HUGSIM confirmation and execution-control tables."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"delivery/replication/hugsim-portable"
specs={
    "confirmation":("confirm48-b1","paired-confirmation-cases.jsonl","confirmatory-summary.json"),
    "pace-stopping-rule":("uncapped-bba16-a1","paired-stopping-pace-cases.jsonl","pace-stopping-rule-effects.json"),
    "whole-clock-stopping-rule":("uncapped-ba16-a1","stopping-rule-four-cells.jsonl","ba-stopping-rule-effects.json"),
}

def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    OUT.mkdir(exist_ok=True)
    script=ROOT/"src/hug/reproduce_portable.py"
    target=OUT/"reproduce.py";shutil.copyfile(script,target)
    manifest={target.name:sha(target.read_bytes())}
    for name,(run,table,summary) in specs.items():
        folder=ROOT/"logs/hug"/run
        evidence=json.loads((folder/"portable-verification.json").read_bytes())
        for source,suffix,field in ((table,".jsonl","table_sha256"),(summary,".json","scientific_summary_sha256")):
            content=(folder/source).read_bytes()
            if sha(content)!=evidence[field] or b"/mnt/" in content or b"dlcapsaa" in content:
                raise ValueError(f"Verification failed for {name}")
            dest=OUT/(name+suffix);dest.write_bytes(content);manifest[dest.name]=sha(content)
    revision=ROOT/"logs/hug/rankmatched-bab16-v1"
    check=json.loads((revision/"rankmatched-portable-verification.json").read_bytes())
    hashes=check["verified_sha256"]
    table=revision/"rankmatched-four-cells.jsonl"
    raw=revision/"rankmatched-factorial-effects.json"
    code=ROOT/"src/hug/rankmatched/reproduce.py"
    for source in (table,raw,code):
        assert sha(source.read_bytes())==hashes[source.name]
    source=json.loads(raw.read_bytes())
    reduced={k:source[k] for k in ("n","source_groups","contrast_order","contrast_coefficients","estimates")}
    bundle={"rankmatched-four-cells.jsonl":table.read_bytes(),
            "rankmatched-factorial.json":(json.dumps(reduced,indent=2)+"\n").encode(),
            "reproduce_rankmatched.py":code.read_bytes()}
    for public_name,data in bundle.items():
        assert b"/mnt/" not in data and b"dlcapsaa" not in data
        (OUT/public_name).write_bytes(data);manifest[public_name]=sha(data)
    (OUT/"SHA256.json").write_text(json.dumps(manifest,indent=2)+"\n")
if __name__=="__main__":main()
