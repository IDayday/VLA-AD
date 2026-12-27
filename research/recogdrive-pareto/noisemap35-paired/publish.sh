#!/usr/bin/env bash
# Run in the isolated R35 source clone. Only an explicit public file list leaves the server.
set -eo pipefail
umask 077
branch=research/recogdrive-experiments
: "${OUT35:?}" "${PUBLISH35:?absolute path of separate publish clone}"
scope=research/recogdrive-pareto/noisemap35-results
cd "$PUBLISH35"
[[ "$(git branch --show-current)" == "$branch" ]] || exit 2
mkdir -p "$scope"
exec 9>"$OUT35/private/publish.lock"
flock 9
python - "$OUT35/public" "$scope" <<'PY'
from pathlib import Path
from shutil import copyfile
import sys
root,dest=map(Path,sys.argv[1:])
for rule in ("panel.json","settings/*.json","switch/*.json.gz","paired/*.json.gz",
             "paired_holdout/*.json.gz","jobs/*.json"):
    for src in root.glob(rule):
        target=dest/src.relative_to(root)
        target.parent.mkdir(exist_ok=True,parents=True)
        copyfile(src,target)
PY
git add -f -- "$scope"
if ! git diff --cached --quiet -- "$scope"; then
  git commit --only -m "R35: publish anonymized paired counters and completed jobs" -- "$scope"
fi
for attempt in 1 2 3 4 5; do
  git fetch origin "$branch"
  git rebase FETCH_HEAD
  if git push origin "HEAD:refs/heads/$branch"; then exit 0; fi
  sleep 6
done
exit 1
