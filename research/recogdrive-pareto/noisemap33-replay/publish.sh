#!/usr/bin/env bash
# Run only in the independent R33 checkout. No access to the R32 Git index.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${OUT33:?required}"
[[ "${R33_PUBLISH:-}" == 1 ]] || { echo 'Set R33_PUBLISH=1 in the isolated R33 checkout.' >&2; exit 2; }
exec 8>"$OUT33/publish.lock"
flock -n 8
dst=research/recogdrive-pareto/noisemap33-results
branch=research/recogdrive-experiments
remote="${R33_REMOTE:-origin}"
python -B export33.py
cd ../../..
git add -f -- "$dst"
if [[ -n "$(git status --porcelain -- "$dst")" ]]; then
  git commit -m "R33: record completed replay counters and job state" -- "$dst"
fi
for attempt in 1 2 3; do
  git fetch "$remote" "$branch"
  git merge --no-edit FETCH_HEAD
  if git push "$remote" "HEAD:$branch"; then exit 0; fi
  sleep 5
done
exit 1
