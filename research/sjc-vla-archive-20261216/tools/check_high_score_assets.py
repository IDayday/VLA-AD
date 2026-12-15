#!/usr/bin/env python3
"""Report required external asset availability without importing accelerator code."""
import argparse
import json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);args=p.parse_args()
 configured=json.loads(args.assets.read_text());root=Path(__file__).resolve().parents[1]
 required=json.loads((root/'assets.example.json').read_text())
 rows=[]
 for name in required:
  value=configured.get(name)
  state='NOT_CONFIGURED' if not isinstance(value,str) or value.startswith('<SET_') else 'PRESENT' if Path(value).expanduser().exists() else 'MISSING'
  rows.append({'asset':name,'status':state})
 good=all(row['status']=='PRESENT' for row in rows)
 print(json.dumps({'status':'PASS' if good else 'EXTERNAL_ASSETS_REQUIRED','assets':rows,'accelerator_imported':False},ensure_ascii=False,indent=2))
 return 0 if good else 2

if __name__=='__main__': raise SystemExit(main())
