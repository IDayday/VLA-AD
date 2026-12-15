"""Check specific evidence that generic class and direction judgments miss."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import sys

from PIL import Image

from prepare import TASK, TIMES, WORK, digest, read, write


QUESTIONS = {
    "R-2": """Four frames of the same cyclist are shown from left to right. Examine each frame independently.
Is there a human sitting astride an anatomically plausible bicycle, with a connected frame and round
wheels or a natural partly hidden wheel? A bent or broken wheel, a cyclist fused with the bicycle, or
a bicycle with a physically impossible riding posture should be scored as broken. Choose plausible
when the visible parts make sense, broken for a clear shape problem, or unclear when too little is visible.
Reply exactly as four words in time order, separated by spaces. Use plausible, broken, or unclear.""",
    "R-3": """Four frames of the same small wheeled delivery robot are shown from left to right. Examine each
frame independently. Identify what is directly underneath the bottom of its wheels. Choose pavement
when wheels visibly rest on a street or sidewalk, vegetation when they are in bushes or grass,
other when they visibly float or merge into another object, and unclear when the wheels or surface
cannot be verified. Reply exactly as four words in time order, separated by spaces.
Use pavement, vegetation, other, or unclear.""",
}
WORDS = {
    "R-2": ("plausible", "broken", "unclear"),
    "R-3": ("pavement", "vegetation", "other", "unclear"),
}


def appearances(items):
    if not items:
        return []
    import torch

    sys.path.insert(0, str(TASK / "code/phase4"))
    from judge import load_model

    model, processor = load_model()
    by_category = defaultdict(list)
    for item in items:
        by_category[item["category"]].append(item)
    output = []
    for category, entries in by_category.items():
        conversation = [dict(role="user", content=[dict(type="image"),
                                                   dict(type="text", text=QUESTIONS[category])])]
        prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        for start in range(0, len(entries), 6):
            group = entries[start:start + 6]
            images = []
            for item in group:
                with Image.open(item["board"]) as full:
                    images.append(full.crop((0, 160, 896, 320)).convert("RGB"))
            encoded = processor(images=images, text=[prompt] * len(group), padding=True,
                                return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                tokens = model.generate(**encoded, do_sample=False, max_new_tokens=28, use_cache=True)
            texts = processor.batch_decode(tokens[:, encoded.input_ids.shape[1]:], skip_special_tokens=True)
            for item, text in zip(group, texts, strict=True):
                pattern = r"\b(?:" + "|".join(WORDS[category]) + r")\b"
                values = re.findall(pattern, text.lower())
                if len(values) != 4:
                    values = ["unclear"] * 4
                output.append(dict(item, raw=text, evidence=values, board_sha256=digest(item["board"])))
    return output


def robot_batch(batch):
    root = WORK / batch
    audit_path = root / "audit.json"
    audit = read(audit_path)
    assert audit["status"] == "PASS"
    ids = {row["sample_id"] for row in audit["rows"]
           if row["category"] == "R-3" and row["decision"] == "RETAIN"}
    items = []
    for row in read(root / "ready.json")["episodes"]:
        sid = row["sample_id"]
        if sid in ids:
            for view in row["views"]:
                name = view["camera"]
                board = root / "pixels" / f"{sid}--{name}" / "board.jpg"
                items.append(dict(sample_id=sid, category="R-3", camera=name, board=str(board),
                                  visible=[TIMES.index(frame) for frame in view["frames"]]))
    checks = appearances(items)
    write(root / "appearance.json", dict(status="PASS", audit_sha256=digest(audit_path), rows=checks))
    print("ROBOT_APPEARANCE", batch, len(ids), len(checks), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--batch")
    args = parser.parse_args()
    if args.batch:
        robot_batch(args.batch)
        return
    if args.manifest is None or args.output is None:
        parser.error("provide a manifest and output, or --batch")
    values = appearances(read(args.manifest))
    write(args.output, dict(status="PASS", input_sha256=digest(args.manifest), rows=values))
    for item in values:
        print(item["sample_id"], item["evidence"], flush=True)


if __name__ == "__main__":
    main()
