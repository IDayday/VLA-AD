#!/usr/bin/env bash
set -euo pipefail
task_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$task_dir"
out_dir=cache/replanning-checked-pages
mkdir -p "$out_dir"
/mnt/workspace/latex-tools/bin/pdf-inspect paper/replanning/build/main.pdf --render-dir "$out_dir" --pages all >"$out_dir/inspect.json"
python3 -B - "$out_dir" <<'PY'
from pathlib import Path
from PIL import Image,ImageDraw
import json,sys
root=Path(sys.argv[1])
detail=json.loads((root/'inspect.json').read_text());n=detail['pages']
sheet=Image.new('RGB',(750,335*((n+2)//3)),'#eeeeee');d=ImageDraw.Draw(sheet)
for i in range(n):
    file=root/f'page-{i+1:03d}.png'
    with Image.open(file) as source: a=source.convert('RGB')
    a.thumbnail((240,308));x=i%3*250+5;y=i//3*335+4;sheet.paste(a,(x,y));d.text((x,y+309),str(i+1),fill='#222222')
sheet.save(root/'contact.png')
print(n,detail['sha256'])
PY
