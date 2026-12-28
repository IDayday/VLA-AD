#!/usr/bin/env bash
# Invoke only from a dedicated R36 run copy. The destination is a separate clone.
set -eo pipefail
umask 077
branch=research/recogdrive-experiments
: "${OUT36:?}" "${PUBLISH36:?dedicated clean publish clone}"
scope=research/recogdrive-pareto/noisemap36-results
[[ "$OUT36" == /* && "$PUBLISH36" == /* && "$PUBLISH36" != "$OUT36" ]]
cd "$PUBLISH36"
[[ "$(git branch --show-current)" == "$branch" ]]
exec 9>"$OUT36/private/publish.lock"
flock 9
python - "$OUT36/public" "$scope" <<'PY'
import subprocess
from pathlib import Path
import sys
from shutil import copyfile
src,dest=map(Path,sys.argv[1:])
# Explicit job names only. No per-scene files, raw logs, path globs, or hashes.
files=["panel.json","jobs/panel.json"]
for arm in ("D0","A10","A20"):
    for split in ("cal","rep"):
        for shard in (0,1):
            label=f"{arm}-{split}-{shard}"
            files.extend(("counts/"+label+".json.gz","jobs/sample-"+label+".json",
                          "jobs/export-"+label+".json"))
to_stage=[]
for name in files:
    if not (src/name).exists():
        continue
    out=dest/name
    out.parent.mkdir(exist_ok=True,parents=True)
    copyfile(src/name,out)
    to_stage.append(str(out))
if to_stage:
    subprocess.run(["git","add","-f","--",*to_stage],check=True)
    if subprocess.run(["git","diff","--cached","--quiet","--",*to_stage]).returncode==1:
        subprocess.run(["git","commit","--only","-m","R36: record paired pilot and event counters",
                        "--",*to_stage],check=True)
PY
for attempt in 1 2 3 4 5; do
  git fetch origin "$branch"
  git rebase FETCH_HEAD
  if git push origin "HEAD:refs/heads/$branch"; then exit 0; fi
  sleep 6
done
exit 1
