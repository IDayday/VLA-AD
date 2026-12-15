"""Preserve the referee's returned text and its tool-access record without exposing author materials."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


def main():
    cli=ArgumentParser()
    cli.add_argument("session",type=Path)
    cli.add_argument("input",type=Path)
    cli.add_argument("stem")
    cli.add_argument("--turn",type=int,default=1)
    args=cli.parse_args()
    registration=json.loads(args.input.read_bytes())
    desk=Path(registration["desk"])
    h=sha256((desk/"paper.pdf").read_bytes()).hexdigest()
    if h!=registration["pdf_sha256"]:
        raise ValueError("Presented PDF changed")
    turns=[]
    with args.session.open() as stream:
        meta=json.loads(stream.readline())["payload"]
        for line in stream:
            e=json.loads(line)
            r=e["payload"]
            if e["type"]=="turn_context":
                turns.append(dict(turn=r["turn_id"],model=r["model"],effort=r["effort"],calls=[],final=None))
            if not turns or e["type"]!="response_item":
                continue
            turn=turns[-1]
            if r["type"] in ("custom_tool_call","function_call"):
                turn["calls"].append(dict(name=r["name"],input=r.get("input",r.get("arguments",""))))
            if r.get("role")=="assistant" and r.get("phase")=="final_answer":
                turn["final"]="".join(v["text"] for v in r["content"] if v.get("type") in ("output_text","text"))
    turn=turns[args.turn-1]
    text=turn["final"]
    if not text or turn["model"]!="gpt-6.2-astra" or turn["effort"]!="max":
        raise ValueError("Missing referee decision or unexpected model configuration")
    path=args.input.parent/(args.stem+".md")
    if path.exists() and path.read_text()!=text:
        raise ValueError("Existing review differs")
    path.write_text(text)
    del turn["final"]
    item=dict(**turn,pdf_sha256=h,review_sha256=sha256(text.encode()).hexdigest(),
              independent_session=meta["id"],path=meta.get("agent_path"),time_of_initial_session=meta["timestamp"])
    path.with_name(args.stem+"-audit.json").write_text(json.dumps(item,indent=2,ensure_ascii=False)+"\n")
    print(path.name,len(text),len(turn["calls"]),turn["model"],turn["effort"])


if __name__=="__main__":main()
