#!/bin/sh
# Run from the unpacked board_probe directory on the TDA4VH.
set -eu
result="${1:?Supply a new absolute result directory}"
test -s ./manifest.json
test -x ./benchmark
sh ./run_tidl.sh "$result"
cp ./manifest.json "$result/probe_manifest.json"
