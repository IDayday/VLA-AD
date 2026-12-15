#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$(readlink -f -- "${BASH_SOURCE[0]}")")/navsafe_team_env.sh"
if [[ -n "${NAVSAFE_TEAM_CALLBACK:-}" && -n "${NAVSAFE_TEAM_CALLBACK_PYTHON:-}" && "${*: -1}" == callback ]]; then
  unset PYTHONHOME PYTHONPATH
  if [[ -n "${NAVSAFE_TEAM_CALLBACK_LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="$NAVSAFE_TEAM_CALLBACK_LD_LIBRARY_PATH"
  else
    unset LD_LIBRARY_PATH
  fi
  exec "$NAVSAFE_TEAM_CALLBACK_PYTHON" -u -B "$@"
fi
exec "$NAVSAFE_TEAM_PY310" -u -B "$@"
