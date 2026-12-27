#!/usr/bin/env bash
# Private environment files provide paths to existing inputs and unique outputs.
# Run once on each allocated node using detached process/session execution.
bash ../noisemap32-dial/node32.sh "$PRIVATE_ENV32"
# Publish already-written counters from each private output root.
bash ../noisemap32-dial/run.sh emit --out "$OUT32" --seed 901931 --dest "$RESULTS32/data/$NODE32"
