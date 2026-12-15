#!/usr/bin/env bash
set -euo pipefail
port=${!#}
[[ $port == port=* ]]
command=("${@:1:$#-1}")
exec "${command[@]}" "--${port}"
