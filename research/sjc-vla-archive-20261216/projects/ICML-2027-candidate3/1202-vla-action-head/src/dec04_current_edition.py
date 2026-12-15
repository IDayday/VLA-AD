"""Select the most recent separately sealed manuscript with two verified independent direct reads."""
from residual_panel import ROOT,read,sha


def current():
    pointer=ROOT/"delivery/preferred-manuscript.json"
    label=read(pointer)["label"] if pointer.is_file() else "submission-f"
    bundle=ROOT/"delivery"/label
    accept=read(bundle/"review-acceptance.json")
    packet=read(ROOT/"reviews/ledger"/(label+".json"))
    pdf=sha(bundle/"manuscript.pdf")
    if (accept["status"]!="PASS" or accept["same_file_direct_accepts"]!=2 or packet["pdf"]!=pdf
            or pdf!=accept["paper_sha256"] or len({r["thread"] for r in accept["direct_reviews"]})!=2):
        raise ValueError("A manuscript may become primary only with two first reads of the identical PDF")
    if pointer.is_file():
        p=read(pointer)
        if pdf!=p["paper"] or sha(bundle/"review-acceptance.json")!=p["receipt_sha256"]:
            raise ValueError("Preferred-edition pointer does not match its frozen acceptance")
    check=packet["selfcheck_at_issue"]
    if check["status"]!="PASS" or check["pdf"]!=pdf or check["last_main_body_page"]>8:
        raise ValueError("Current edition differs from its format-checked review attachment")
    return bundle,check,accept
