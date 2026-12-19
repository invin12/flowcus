#!/bin/sh
set -eu

output="${HEAPTRACK_OUTPUT:-/profiles/flowcus.heaptrack}"
mkdir -p "$(dirname "$output")"

exec heaptrack -o "$output" /usr/local/bin/flowcus "$@"
