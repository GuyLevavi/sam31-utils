#!/usr/bin/env bash
# usage: bash reassemble.sh <DEST_DIR>   (run from anywhere; shards sit next to this script)
set -euo pipefail
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")"); dest=$(realpath -m "$1"); cd "$here"
name=$(cat KITNAME); want=$(cat SHARDCOUNT); have=$(ls "$name".tar.b64.* | wc -l | tr -d ' ')
[ "$want" = "$have" ] || { echo "expected $want shards, found $have"; exit 1; }
sha256sum --quiet -c SHA256SUMS || { echo "re-copy the FAILED shard(s)"; exit 1; }
got=$(cat "$name".tar.b64.* | base64 -d | sha256sum | awk '{print $1}')
[ "$got" = "$(awk '{print $1}' "$name.tar.sha256")" ] || { echo "tar sha256 mismatch"; exit 1; }
mkdir -p "$dest"; cat "$name".tar.b64.* | base64 -d | tar -C "$dest" -xpf -
echo "[ok] $dest/$name"
