source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"
if [[ $STAGE6 = /mnt/sjc_workspace/* ]]; then
    PY="$STAGE6/work/zhangt-ppu-venv/bin/python"
    export PY
fi
