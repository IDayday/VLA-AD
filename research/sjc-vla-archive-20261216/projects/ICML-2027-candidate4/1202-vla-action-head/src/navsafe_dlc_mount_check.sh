#!/usr/bin/env bash
set -euo pipefail
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out="$task/records/navsafe-team-mount-probe.json"
unshare --user --map-root-user --mount --propagation private bash -c '
  set -euo pipefail
  mount --bind /mnt/zhangt_workspace /mnt/zhangt_workspace
  mount -o remount,bind,ro /mnt/zhangt_workspace
  python3 -B -c "from pathlib import Path; rows=[l.split() for l in Path(\"/proc/self/mountinfo\").read_text().splitlines()]; assert any(r[4]==\"/mnt/zhangt_workspace\" and \"ro\" in r[5].split(\",\") for r in rows)"
  test -r /mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/dlc_deployment/final_summary.json
'
python3 -B - "$out" <<'PY'
import json,os,socket,sys
from pathlib import Path
from datetime import datetime,timezone
p=Path(sys.argv[1]);p.write_text(json.dumps({'status':'private_mount_namespace_readonly_senior_passed','host':socket.gethostname(),'utc':datetime.now(timezone.utc).isoformat()})+'\n')
PY
