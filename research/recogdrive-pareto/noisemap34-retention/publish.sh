#!/usr/bin/env bash
# Use a separate, publication-only checkout. Do not run in a training checkout.
set -eo pipefail
umask 077
branch=research/recogdrive-experiments
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PUBLISH34:?set an isolated publication worktree on the research branch}"
if [[ "$(git branch --show-current)" != "$branch" ]]; then
  echo 'Use a dedicated checkout on research/recogdrive-experiments' >&2
  exit 2
fi
scope=research/recogdrive-pareto/noisemap34-results
mkdir -p "$scope"
bash "$here/run.sh" export --dest "$PWD/$scope" --seed "${SEED34:-901931}"
git add -A -f -- "$scope"
if ! git diff --cached --quiet -- "$scope"; then
  git commit --only -m 'R34: record anonymous counters and execution state' -- "$scope"
fi
for attempt in 1 2 3 4; do
  git fetch origin "$branch"
  git rebase FETCH_HEAD
  if git push origin "HEAD:refs/heads/$branch"; then exit 0; fi
  sleep 6
done
exit 1
