"""Render paired first/last camera frames from recorded B09 HTTP observations."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.reframing.dataset import encode_view
from training.subject.world import manifest, read_photo
from training.subject.report import scored


def read(path):
    return {
        (r["id"], r["start"]): r for r in map(json.loads, path.read_text().splitlines())
    }


def render(source, baseline, candidate, out, reader=read_photo):
    canvas = Image.new("RGB", (900, 380), "#181a1c")
    draw = ImageDraw.Draw(canvas)
    with reader(source) as photo:
        for i, run in enumerate((baseline, candidate)):
            events = run["events"]
            for j, e in enumerate((events[0], events[len(events) // 2], events[-1])):
                data = encode_view(photo, e["view"], run["aspect"])
                if hashlib.sha256(data).hexdigest() != e["jpeg_sha256"]:
                    raise ValueError("Example differs from the JPEG sent in this observation")
                img = Image.open(io.BytesIO(data))
                img.thumbnail((294, 154))
                x = j * 300
                y = i * 190
                canvas.paste(img, (x + (300 - img.width) // 2, y))
                draw.text(
                    (x + 5, y + 156),
                    f"{run['model']}   step {events.index(e) + 1}/{len(events)}   {e['signal']}",
                    fill="white",
                )
                draw.text(
                    (x + 5, y + 171),
                    f"subject box visible: {e['visible']:.1%}",
                    fill="white",
                )
    canvas.save(out, quality=91)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("directory", type=Path)
    a = cli.parse_args()
    base, cand = read(a.baseline), read(a.candidate)
    sources = {r["id"]: r for r in manifest(next(iter(base.values()))["split"])}
    remaining = {"recovered", "missed", "intact"}
    a.directory.mkdir(parents=True, exist_ok=True)
    for key in sorted(base):
        before, after = base[key], cand[key]
        hit = scored(after)["success"]
        if key[1] == "full":
            label = "intact" if hit else None
        elif hit and not scored(before)["success"]:
            label = "recovered"
        elif not hit and any(e["signal"] != "no_guidance" for e in after["events"]):
            label = "missed"
        else:
            continue
        if label in remaining:
            src = sources[key[0]]
            render(src, before, after, a.directory / (label + ".jpg"))
            print(
                label,
                src["id"],
                src["title"],
                src["author"],
                src["source"],
                src["license"],
                key[1],
            )
            remaining.remove(label)


if __name__ == "__main__":
    main()
