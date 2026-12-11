#!/bin/sh
set -eu

source_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$source_dir"

snapshot() {
    find . -path ./build -prune -o -type f \( \
        -name '*.tex' -o -name '*.bib' -o -name '*.sty' -o -name '*.bst' -o \
        -name '*.cls' -o -name '*.png' -o -name '*.jpg' -o -name '*.jpeg' -o \
        -name '*.pdf' -o -name '*.eps' \
    \) -exec cksum {} + | LC_ALL=C sort
}

build() {
    if ! ./build.sh; then
        printf '%s\n' 'Build failed. Waiting for the next save.' >&2
    fi
}

previous=$(snapshot)
printf 'Watching %s for saves. Press Ctrl+C to stop.\n' "$source_dir"
build

while true; do
    sleep 1
    current=$(snapshot)
    if [ "$current" != "$previous" ]; then
        previous=$current
        build
    fi
done
