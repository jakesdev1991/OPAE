#!/usr/bin/env bash
OUT="opae_dump.md""$OUT"
find . -type f ! -name "opae_dump.md" | sort | while read -r f; do
echo "## $f" >> "$OUT"
echo '' >> "$OUT" cat "$f" >> "$OUT" echo '
echo >> "$OUT"
done
chmod +x make_dump.sh
./make_dump.sh
