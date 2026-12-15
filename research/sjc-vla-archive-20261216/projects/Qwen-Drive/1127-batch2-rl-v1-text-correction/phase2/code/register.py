from pathlib import Path
from paths import PHASE, RUN, WORK, TOKENS, read, request, write


def first_failure(token):
    for n in range(1,10):
        path=WORK/"requests"/token/str(n)
        if not (path/"decision.json").exists():continue
        r=read(path/"decision.json")
        if not r["rows"][0]["pass"]:
            return path
    return None

if __name__=="__main__":
    for token in TOKENS:
        previous=first_failure(token)
        if previous:
            request(token,"previous_main_fail",read(previous/"request.json")["text"],archive=str(previous))
        card_path=PHASE/"cards"/f"{token}.json"
        if not card_path.exists(): continue
        card=read(card_path)
        assert card['token']==token and card['axis'] in ('longitudinal','lateral') and card['direction'] in (-1,1),card
        for key in ('paraphrase','target'):
            text="<think>\n\n</think>\n\n"+card[key]
            request(token,key,text,card=card)
        if token=="26c7d824277759fa":
            text=("Keep moving at the same speed and follow the road ahead as it curves "
                  "to the left under the overpass.")
            request(token,"exact_control","<think>\n\n</think>\n\n"+text,
                    reason="secondary exact-length sensitivity for original one-token mismatch")
