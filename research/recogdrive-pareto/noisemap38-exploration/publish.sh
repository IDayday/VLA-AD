#!/usr/bin/env bash
# Only enumerated public aggregates, never source auto-copy or private artifacts.
set -eo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${OUT38:?private root}" "${PUBLISH38:?dedicated clean publication clone}"
branch=research/recogdrive-experiments
[[ "$OUT38" == /* && "$PUBLISH38" == /* && "$PUBLISH38" != "$OUT38" ]]
[[ "$(git -C "$PUBLISH38" branch --show-current)" == "$branch" ]]
mkdir -p "$OUT38/private"
publish() (
  exec 9>"$OUT38/private/publish.lock"
  flock 9
  python -B - <<'PY'
from queue38 import root,allowed
from pathlib import Path
from shutil import copyfile
import os,subprocess
dest=Path(os.environ["PUBLISH38"])
scope=Path("research/recogdrive-pareto/noisemap38-results")
def git(*args,check=True):
    return subprocess.run(["git",*args],cwd=dest,check=check).returncode
paths=[]
for name in allowed():
    p=scope/name
    target=dest/p
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_name(target.name+".part")
        copyfile(root()/"public"/name,tmp)
        tmp.replace(target)
    paths.append(str(p))
if paths:
    git("add","-f","--",*paths)
    if git("diff","--cached","--quiet","--",*paths,check=False)==1:
        git("commit","--only","-m","R38: record exploration, native rollout and training counters","--",*paths)
PY
  for attempt in 1 2 3 4 5; do
    git -C "$PUBLISH38" fetch origin "$branch" && git -C "$PUBLISH38" rebase FETCH_HEAD || return 1
    if git -C "$PUBLISH38" push origin "HEAD:refs/heads/$branch"; then return 0; fi
    sleep 10
  done
  return 1
)
if [[ "${1:-}" != "--watch" ]]; then publish; exit; fi
exec 8>"$OUT38/private/publisher.lock"
flock -n 8
last=0
while true; do
  read -r n total < <(python -B -c 'from queue38 import jobs,done; a=list(jobs()); print(sum(done(j.name) for j in a),len(a))')
  echo "R38 events $n/$total"
  if [[ "$n" != "$last" || "$n" == "$total" || -e "$OUT38/YIELD" ]]; then
    publish
    last=$n
  fi
  if [[ "$n" == "$total" || -e "$OUT38/YIELD" ]]; then break; fi
  if [[ "$n" == 0 ]]; then sleep 30; else sleep 600; fi
done
