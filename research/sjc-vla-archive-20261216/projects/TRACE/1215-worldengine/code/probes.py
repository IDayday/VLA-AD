from pathlib import Path
import json
for f in sorted(Path('receipts/probes').glob('*.json')):
 try:d=json.loads(f.read_text())
 except OSError:continue
 print(d['node'],d['proxy'],round(d.get('MBps',0),2),[(r['curl'],r['status']) for r in d.get('tests',[])])
