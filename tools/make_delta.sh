#!/usr/bin/env bash
# make_delta.sh - one self-applying bash file that upgrades any of several earlier kits to NEW_KIT.
#   bash tools/make_delta.sh NEW_KIT OUT.sh LABEL BASE_KIT [BASE_KIT...]
# The output checks its own sha256, accepts a kit that matches any base, backs up replaced files to
# KIT/.delta_backup_LABEL, is idempotent, and refuses locally edited kits (FORCE=1 overrides).
set -euo pipefail
NEW="$(realpath "$1")"; OUTF="$(realpath -m "$2")"; LABEL="$3"; shift 3; BASES=("$@")
[[ ${#BASES[@]} -ge 1 ]] || { echo "usage: $0 NEW_KIT OUT.sh LABEL BASE_KIT..." >&2; exit 1; }
# Never in an update: what is made on the pod, and the package setup, which a pod may do its own way.
EXCL='^(\.venv/|wheelhouse/|\.delta_backup|env/label_ui_local\.|env/label_ui_env\.|pyproject\.toml$|uv\.(lock|toml)$|scripts/install\.sh$)'
P="$(mktemp -d)"; trap 'rm -rf "$P"' EXIT
list() { (cd "$1" && find . -type f -o -type l | sed 's|^\./||' | grep -Ev "$EXCL" | sort); }
list "$NEW" > "$P/new.lst"; : > "$P/changed.txt"; : > "$P/deleted.txt"
for b in "${BASES[@]}"; do
  list "$b" > "$P/base.lst"
  while read -r f; do cmp -s "$NEW/$f" "$b/$f" 2>/dev/null || echo "$f"; done < "$P/new.lst" >> "$P/changed.txt"
  comm -23 "$P/base.lst" "$P/new.lst" >> "$P/deleted.txt"
done
sort -u -o "$P/changed.txt" "$P/changed.txt"; sort -u -o "$P/deleted.txt" "$P/deleted.txt"
i=0; for b in "${BASES[@]}"; do i=$((i+1))
  (cd "$b" && cat "$P/changed.txt" "$P/deleted.txt" | sort -u | while read -r f; do if [ -f "$f" ]; then sha256sum "$f"; fi; done) > "$P/BASE_$i.sha256"; done
(cd "$NEW" && xargs -d '\n' sha256sum < "$P/changed.txt") > "$P/NEW.sha256"
(cd "$NEW" && tar --owner=0 --group=0 -cf "$P/files.tar" -T "$P/changed.txt")
(cd "$P" && tar --owner=0 --group=0 -czf payload.tgz files.tar changed.txt deleted.txt NEW.sha256 BASE_*.sha256)
SHA=$(sha256sum "$P/payload.tgz" | cut -d' ' -f1)
mkdir -p "$(dirname "$OUTF")"
cat > "$OUTF" <<HEAD
#!/usr/bin/env bash
# label_ui_kit delta -> $LABEL. Self-contained: payload appended below. Accepts any of ${#BASES[@]} earlier kit(s).
# usage: bash $(basename "$OUTF") [KIT_DIR=~/label_ui/label_ui_kit]      FORCE=1 to skip the base check
set -euo pipefail
KIT="\${1:-\$HOME/label_ui/label_ui_kit}"
PAYLOAD_SHA=$SHA
NB=${#BASES[@]}
LABEL=$LABEL
HEAD
cat >> "$OUTF" <<'BODY'
[ -f "$KIT/README_POD.md" ] && [ -d "$KIT/primary/vsl" ] || { echo "[delta] not a label_ui_kit dir: $KIT" >&2; exit 1; }
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
sed -n '/^__PAYLOAD_BELOW__$/,$p' "$0" | tail -n +2 | base64 -d > "$T/p.tgz" 2>/dev/null || true
echo "$PAYLOAD_SHA  $T/p.tgz" | sha256sum -c --status || { echo "[delta] this file is corrupted (payload sha256 mismatch): copy it again" >&2; exit 1; }
mkdir "$T/p"; tar --no-same-owner -xzf "$T/p.tgz" -C "$T/p"
cd "$KIT"
if (sha256sum -c --status "$T/p/NEW.sha256" 2>/dev/null) && ! grep -q . <(while read -r f; do [ -e "$f" ] && echo "$f"; done < "$T/p/deleted.txt"); then
  echo "[delta] already applied: $KIT"; exit 0
fi
ok=0; for i in $(seq "$NB"); do sha256sum -c --status "$T/p/BASE_$i.sha256" 2>/dev/null && ok=1 && break; done
if [ "${FORCE:-0}" != 1 ] && [ "$ok" != 1 ]; then
  echo "[delta] the kit is not one of the expected earlier kits (locally edited files?). Nothing changed. FORCE=1 to overwrite anyway." >&2; exit 1
fi
B="$KIT/.delta_backup_$LABEL"; rm -rf "$B"; mkdir -p "$B"
while read -r f; do [ -e "$f" ] && { mkdir -p "$B/$(dirname "$f")"; cp -a "$f" "$B/$f"; }; done < <(cat "$T/p/changed.txt" "$T/p/deleted.txt")
tar --no-same-owner -xf "$T/p/files.tar" -C "$KIT"
while read -r f; do [ -n "$f" ] && rm -f "$f"; done < "$T/p/deleted.txt"
sha256sum -c --quiet "$T/p/NEW.sha256" || { echo "[delta] verify failed after apply; originals are in $B" >&2; exit 1; }
echo "[delta] applied $(wc -l < "$T/p/changed.txt") files, removed $(wc -l < "$T/p/deleted.txt") (backup: $B)"
echo "[delta] restart the labeler:  bash $KIT/scripts/stop.sh; bash $KIT/scripts/start_primary.sh   then hard-refresh the browser (Ctrl+Shift+R)"
exit 0
__PAYLOAD_BELOW__
BODY
base64 -w 76 "$P/payload.tgz" >> "$OUTF"
(cd "$(dirname "$OUTF")" && sha256sum "$(basename "$OUTF")" > "$(basename "$OUTF").sha256")
echo "[delta] $OUTF: $(wc -l < "$P/changed.txt") changed, $(wc -l < "$P/deleted.txt") removed, $(stat -c %s "$OUTF") bytes"
