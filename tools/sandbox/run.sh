#!/usr/bin/env bash
# Run a script inside the locked-down container.
#
#   tools/sandbox/run.sh SCRIPT SOURCE_DIR OUT_DIR [script args...]
#
# e.g. tools/sandbox/run.sh tools/datasets/katowice/convert.py SRC OUT
#
# The script's folder is mounted read-only at /job, SOURCE_DIR read-only at
# /src and OUT_DIR read-write at /out. A requirements.txt next to the script is
# installed when the image is built, the only time the network is reachable.
# The container gets nothing else: no network, no other host paths, no
# capabilities, a read-only root and a small tmpfs. OUT_DIR must be new or
# empty, so anything in it afterwards was written by the script.
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: $0 SCRIPT SOURCE_DIR OUT_DIR [args...]" >&2
    exit 2
fi

script=$1 src=$2 out=$3
shift 3
here=$(cd "$(dirname "$0")" && pwd)

[[ -f "$script" ]] || { echo "no script $script" >&2; exit 2; }
[[ -d "$src" ]] || { echo "no source dir $src" >&2; exit 2; }
mkdir -p "$out"
if [[ -n "$(ls -A "$out")" ]]; then
    echo "$out is not empty; remove it or pick another output dir" >&2
    exit 2
fi

job=$(cd "$(dirname "$script")" && pwd)
requirements="$job/requirements.txt"

# The build context holds only the Dockerfile and the requirements, so nothing
# else from the repository reaches the image. One image per requirements set.
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
cp "$here/Dockerfile" "$context/"
if [[ -f "$requirements" ]]; then
    cp "$requirements" "$context/requirements.txt"
else
    : > "$context/requirements.txt"
fi
tag=$(shasum -a 256 "$context/requirements.txt" | cut -c1-12)
image="sokil-sandbox:$tag"
docker build -q -t "$image" "$context" >/dev/null

docker run --rm \
    --network none \
    --read-only \
    --tmpfs /tmp:rw,noexec,nosuid,size=256m \
    --user "$(id -u):$(id -g)" \
    --cap-drop ALL \
    --security-opt no-new-privileges \
    --memory 4g \
    --pids-limit 64 \
    -v "$job:/job:ro" \
    -v "$(cd "$src" && pwd):/src:ro" \
    -v "$(cd "$out" && pwd):/out:rw" \
    "$image" "/job/$(basename "$script")" "$@"
