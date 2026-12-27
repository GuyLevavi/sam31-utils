#!/usr/bin/env bash
# Rebuild the kit from base64 shards. Run inside the shard folder (bash, not fish):
#   bash reassemble.sh [DEST_DIR=.]
# Checks every shard, decodes, checks the tar, extracts (symlinks preserved).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
DEST="${1:-.}"
TARSUM=$(ls *.tar.sha256 | head -1)
NAME="${TARSUM%.tar.sha256}"

echo "== verify $(ls "$NAME".tar.b64.* | wc -l) shards"
sha256sum -c --quiet SHA256SUMS
expected=$(grep -c . SHA256SUMS); present=$(ls "$NAME".tar.b64.* | wc -l)
[[ "$expected" == "$present" ]] || { echo "!! expected $expected shards, found $present"; exit 1; }

echo "== decode -> $NAME.tar"
cat $(ls "$NAME".tar.b64.* | sort) | base64 -d > "$NAME.tar"
sha256sum -c "$TARSUM"

echo "== extract to $DEST"
mkdir -p "$DEST"
tar -xf "$NAME.tar" -C "$DEST"
rm -f "$NAME.tar"
[[ -L "$DEST/$NAME/ffmpeg-7.1.1/lib/libavutil.so.59" ]] && echo "   ffmpeg symlinks ok" \
  || echo "!! ffmpeg symlinks missing (filesystem without symlink support?) - see TROUBLESHOOTING.md"
echo "done: $DEST/$NAME   (shards can be deleted)"
