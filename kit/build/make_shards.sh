#!/usr/bin/env bash
# usage: bash make_shards.sh <SRC_DIR> <OUT_DIR> [SHARD_MB=50]
set -euo pipefail
me=$(dirname "$(realpath "${BASH_SOURCE[0]}")"); src=$(realpath "$1"); out=$(realpath -m "$2"); mb=${3:-50}
name=$(basename "$src"); parent=$(dirname "$src")
mkdir -p "$out"; rm -f "$out/$name".tar.b64.* "$out"/SHA256SUMS
tar -C "$parent" -cf - "$name" | base64 -w0 | split -b "${mb}M" -d -a 4 - "$out/$name.tar.b64."
cd "$out"
ls "$name".tar.b64.* | wc -l | tr -d ' ' > SHARDCOUNT
sha256sum "$name".tar.b64.* > SHA256SUMS
cat "$name".tar.b64.* | base64 -d | sha256sum | awk -v n="$name.tar" '{print $1"  "n}' > "$name.tar.sha256"
echo "$name" > KITNAME
cp "$me/reassemble.sh" .
echo "[shards] $(cat SHARDCOUNT) x ${mb}MB -> $out"
