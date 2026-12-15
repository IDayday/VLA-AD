"""Check first-read reviewer provenance and record its observed paper-only tool access."""
import argparse
import asyncio
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from websockets import unix_connect
from residual_panel import ROOT,read,sha

sys.path.insert(0,"/mnt/workspace/codex-quota-monitor")
from watch import rpc

PARENT="01a235eb-3fe6-7923-988e-b6203caf384c"


async def child(name):
    sock=Path(os.environ["CODEX_HOME"])/"app-server-control/app-server-control.sock"
    async with unix_connect(str(sock)) as c:
        await rpc(c,1,"initialize",{"clientInfo":{"name":"research_review_receipt","version":"1"},
                                   "capabilities":{"experimentalApi":True}})
        await c.send('{"jsonrpc":"2.0","method":"initialized"}')
        data=await rpc(c,2,"thread/list",{"parentThreadId":PARENT,"limit":100,"sourceKinds":["subAgent"]})
    matches=[d for d in data["data"] if re.search(r"(?<![A-Za-z0-9_])"+re.escape(name)+r"(?![A-Za-z0-9_])",
                                                  str(d.get("source","")))]
    if len(matches)!=1:
        raise ValueError(f"Expected one configured reviewer, found {len(matches)}")
    return matches[0]


def main(name,label):
    agent=asyncio.run(child(name))
    if (agent["parentThreadId"],agent["model"],agent["reasoningEffort"],agent["forkedFromId"])!=(PARENT,"gpt-6.2-astra","max",None):
        raise ValueError("The reviewer configuration or fresh-context provenance differs")
    packet=ROOT/"reviews"/"attachments"/label/"submission.pdf"
    if sha(packet)!=read(ROOT/"reviews"/"ledger"/(label+".json"))["pdf"]:
        raise ValueError("Issued packet hash changed")
    binaries={"/mnt/workspace/latex-tools/pdf-venv/bin/python","/mnt/workspace/latex-tools/bin/pdftotext"}
    records=[]
    for line in Path(agent["path"]).open():
        item=json.loads(line);payload=item.get("payload",{})
        if item.get("type")!="response_item" or payload.get("type") not in ("function_call","custom_tool_call"):continue
        req=payload.get("input",payload.get("arguments",""))
        paths=sorted(set(re.findall(r"/mnt/[a-zA-Z0-9._/\-]+",req)))
        outside=[p for p in paths if p!=str(packet) and p not in binaries]
        extra=[x for x in ("web__run","search_query","listdir(","glob(","os.walk(","collaboration.","curl ","wget ") if x in req]
        records.append({"tool":payload["name"],"command_sha256":hashlib.sha256(req.encode()).hexdigest(),
                        "workspace_paths":paths,"outside_issued_material":outside,"extra_access_indicators":extra})
    if not records or not any(str(packet) in r["workspace_paths"] for r in records):
        raise ValueError("No observable read of the issued PDF")
    flags=[r for r in records if r["outside_issued_material"] or r["extra_access_indicators"]]
    proof={"status":"REQUIRES_MANUAL_CHECK" if flags else "PASS","reviewer":name,"thread_id":agent["id"],
           "parent_thread_id":PARENT,"forked_from":None,"model":agent["model"],"reasoning_effort":agent["reasoningEffort"],
           "paper_sha256":sha(packet),"checked_at_utc":datetime.now(timezone.utc).isoformat(),"tool_calls":records,
           "scope":"instrumented reviewer requests and referenced workspace material; the parent separately inspects the scientific review"}
    dest=ROOT/"reviews"/"ledger"/(name+"-access.json")
    dest.write_text(json.dumps(proof,indent=2)+"\n")
    print(proof["status"],name,len(records),sha(packet)[:12],flush=True)
    if flags: raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("reviewer");p.add_argument("packet");a=p.parse_args()
    main(a.reviewer,a.packet)
